"""Per-device rate limiting with a Redis sliding-window log (rolling window, exact counts).

Each device has a sorted set of call timestamps. A Lua script atomically drops calls older than
the window, counts what is left and records the new call if under the limit, so the limit holds
across any number of API replicas.
"""

import logging
import math
import re
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated

import redis
from fastapi import Depends, HTTPException, Request, Response, status

from app.attestation import DEVICE_ID_PATTERN, require_attestation

logger = logging.getLogger(__name__)

_ACQUIRE = """
local key, now, window, limit, member, key_ttl = KEYS[1], tonumber(ARGV[1]),
    tonumber(ARGV[2]), tonumber(ARGV[3]), ARGV[4], tonumber(ARGV[5])
redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
local count = redis.call('ZCARD', key)
if count < limit then
    redis.call('ZADD', key, now, member)
    redis.call('EXPIRE', key, key_ttl)
    return {1, limit - count - 1, 0}
end
-- The next slot frees when entry (count - limit) leaves the window (count > limit if lowered).
local oldest = redis.call('ZRANGE', key, count - limit, count - limit, 'WITHSCORES')
return {0, 0, math.ceil(tonumber(oldest[2]) + window - now)}
"""


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int  # seconds until a slot frees up (0 when allowed)
    token: str  # identifies the recorded call, used to release it


class RateLimiter:
    def __init__(
        self,
        client: redis.Redis,
        limit: int,
        window_seconds: int,
        clock=time.time,
        prefix: str = "ratelimit",
        min_key_ttl: int = 0,
    ):
        """min_key_ttl: keep counter keys at least this long. Set it above the nonce TTL so that
        Redis' volatile-ttl eviction drops nonces before counters under memory pressure."""
        self._redis = client
        self._key_ttl = max(math.ceil(window_seconds), min_key_ttl)
        self._prefix = prefix
        self._script = client.register_script(_ACQUIRE)
        self.limit = limit
        self.window_seconds = window_seconds
        self._clock = clock

    def _key(self, subject: str) -> str:
        return f"{self._prefix}:{subject}"

    def acquire(self, subject: str) -> RateLimitResult:
        """Record one call for the subject (device id, IP, ...) if it is under the limit."""
        token = uuid.uuid4().hex
        allowed, remaining, retry_after = self._script(
            keys=[self._key(subject)],
            args=[self._clock(), self.window_seconds, self.limit, token, self._key_ttl],
        )
        return RateLimitResult(bool(allowed), self.limit, int(remaining), int(retry_after), token)

    def release(self, subject: str, token: str) -> None:
        """Give back a recorded call (e.g. the request failed validation)."""
        self._redis.zrem(self._key(subject), token)


def _charge(limiter: RateLimiter, subject: str, what: str) -> tuple[RateLimitResult, dict]:
    """Record a call or raise 429/503. Returns the result and the rate-limit headers."""
    try:
        result = limiter.acquire(subject)
    except redis.RedisError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "rate limiter unavailable"
        ) from exc

    headers = {
        "X-RateLimit-Limit": str(result.limit),
        "X-RateLimit-Remaining": str(result.remaining),
    }
    if not result.allowed:
        logger.info("rate limit exceeded for %s %s", what, subject)
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"limit of {result.limit} calls per {limiter.window_seconds}s reached",
            headers={**headers, "Retry-After": str(max(1, result.retry_after))},
        )
    return result, headers


def enforce_rate_limit(
    request: Request,
    response: Response,
    device_id: Annotated[str | None, Depends(require_attestation)],
) -> Iterator[str | None]:
    """Charge one call to the (attested) device; refund it if the request then fails."""
    limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        yield device_id
        return
    if not device_id:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "X-Device-Id header is required")
    # Already checked when attestation is on; with it off this keeps Redis key names clean.
    if not re.fullmatch(DEVICE_ID_PATTERN, device_id):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid X-Device-Id")

    result, headers = _charge(limiter, device_id, "device")
    response.headers.update(headers)

    try:
        yield device_id
    except Exception:
        # Bad uploads and server errors shouldn't use up the user's quota.
        try:
            limiter.release(device_id, result.token)
        except redis.RedisError:
            logger.warning("could not release rate-limit slot for device %s", device_id)
        raise


def enforce_nonce_rate_limit(request: Request, response: Response) -> None:
    """Per-client-IP limit on nonce issuance, so the open /v1/nonce endpoint can't be flooded.

    Behind a load balancer, set FORWARDED_ALLOW_IPS so uvicorn uses the real client IP from
    X-Forwarded-For instead of the balancer's address.
    """
    limiter: RateLimiter | None = getattr(request.app.state, "nonce_rate_limiter", None)
    if limiter is None:
        return
    ip = request.client.host if request.client else "unknown"
    _, headers = _charge(limiter, ip, "ip")
    response.headers.update(headers)
