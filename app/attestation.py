"""App attestation with Google Play Integrity and server-issued single-use nonces.

Flow:
  1. App calls POST /v1/nonce with its device id -> server stores a random nonce bound to it.
  2. App requests a Play Integrity token (classic request) using that nonce.
  3. App calls the protected endpoint with X-Device-Id, X-Nonce and X-Integrity-Token.
  4. Server consumes the nonce (single use), decodes the token with Google, checks the verdicts.
"""

import logging
import re
import secrets
import time
from typing import Annotated, Any, Protocol

import redis
from fastapi import Header, HTTPException, Request, status

from app.config import Settings

logger = logging.getLogger(__name__)

PLAY_INTEGRITY_SCOPE = "https://www.googleapis.com/auth/playintegrity"
DECODE_URL = "https://playintegrity.googleapis.com/v1/{package}:decodeIntegrityToken"
DEVICE_ID_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"


class AttestationError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


# ---------------------------------------------------------------- nonces


class NonceStore:
    """Single-use nonces in Redis, each bound to one device and expiring after a TTL."""

    def __init__(self, client: redis.Redis, ttl_seconds: int):
        self._redis = client
        self.ttl_seconds = ttl_seconds

    def issue(self, device_id: str) -> str:
        nonce = secrets.token_urlsafe(32)  # URL-safe base64, no padding: valid Play Integrity nonce
        self._redis.set(f"nonce:{nonce}", device_id, ex=self.ttl_seconds)
        return nonce

    def consume(self, nonce: str, device_id: str) -> bool:
        """Atomically delete the nonce. True only if it existed and belongs to this device."""
        stored = self._redis.getdel(f"nonce:{nonce}")
        return stored is not None and secrets.compare_digest(stored, device_id)


# ---------------------------------------------------------------- Google decode API


class IntegrityDecoder(Protocol):
    def decode(self, token: str) -> dict[str, Any]: ...


class PlayIntegrityDecoder:
    """Decodes an integrity token with Google's server-side API."""

    def __init__(self, package_name: str, timeout: float = 5.0):
        import google.auth
        from google.auth.transport.requests import AuthorizedSession

        credentials, _ = google.auth.default(scopes=[PLAY_INTEGRITY_SCOPE])
        self._session = AuthorizedSession(credentials)
        self._url = DECODE_URL.format(package=package_name)
        self._timeout = timeout

    def decode(self, token: str) -> dict[str, Any]:
        try:
            resp = self._session.post(
                self._url, json={"integrity_token": token}, timeout=self._timeout
            )
        except Exception as exc:
            logger.warning("Play Integrity API unreachable: %s", exc)
            raise AttestationError(503, "attestation service unavailable") from exc
        if resp.status_code == 400:
            raise AttestationError(403, "invalid integrity token")
        if resp.status_code != 200:
            logger.warning("Play Integrity API error %s: %s", resp.status_code, resp.text[:200])
            raise AttestationError(503, "attestation service unavailable")
        try:
            return resp.json()["tokenPayloadExternal"]
        except (ValueError, KeyError) as exc:
            logger.warning("Play Integrity API returned an unexpected body: %s", resp.text[:200])
            raise AttestationError(503, "attestation service unavailable") from exc


# ---------------------------------------------------------------- verdict checks


def check_verdict(
    payload: dict[str, Any], nonce: str, settings: Settings, now: float | None = None
) -> None:
    """Raise AttestationError(403) unless the decoded payload meets our policy."""
    now = time.time() if now is None else now
    request = payload.get("requestDetails", {})
    app = payload.get("appIntegrity", {})
    device = payload.get("deviceIntegrity", {})
    account = payload.get("accountDetails", {})

    def fail(reason: str) -> None:
        logger.info("attestation rejected: %s", reason)
        raise AttestationError(403, f"attestation failed: {reason}")

    if not secrets.compare_digest(str(request.get("nonce", "")), nonce):
        fail("nonce mismatch")
    if request.get("requestPackageName") != settings.android_package_name:
        fail("package mismatch")
    try:
        age = now - int(request.get("timestampMillis", 0)) / 1000
    except (TypeError, ValueError):
        fail("token expired")
    if not -60 <= age <= settings.integrity_max_age_seconds:  # small allowance for clock skew
        fail("token expired")

    if app.get("appRecognitionVerdict") != "PLAY_RECOGNIZED":
        fail("app not recognized by Play")
    if app.get("packageName") != settings.android_package_name:
        fail("package mismatch")
    if settings.android_cert_sha256_digests:
        allowed = set(settings.android_cert_sha256_digests)
        if not allowed.intersection(app.get("certificateSha256Digest", [])):
            fail("signing certificate not allowed")

    verdicts = set(device.get("deviceRecognitionVerdict", []))
    if not set(settings.required_device_verdicts) <= verdicts:
        fail("device integrity")

    if settings.require_licensed and account.get("appLicensingVerdict") != "LICENSED":
        fail("app not licensed")


# ---------------------------------------------------------------- FastAPI dependency


def require_attestation(
    request: Request,
    x_device_id: Annotated[str | None, Header(max_length=128)] = None,
    x_nonce: Annotated[str | None, Header(max_length=512)] = None,
    x_integrity_token: Annotated[str | None, Header(max_length=16384)] = None,
) -> str | None:
    """Returns the attested device id, or None when attestation is disabled."""
    settings: Settings = request.app.state.settings
    if not settings.attestation_enabled:
        return x_device_id

    if not (x_device_id and x_nonce and x_integrity_token):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "X-Device-Id, X-Nonce and X-Integrity-Token headers are required",
        )
    if not re.fullmatch(DEVICE_ID_PATTERN, x_device_id):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid X-Device-Id")
    try:
        valid_nonce = request.app.state.nonce_store.consume(x_nonce, x_device_id)
    except redis.RedisError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "nonce store unavailable") from exc
    if not valid_nonce:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or expired nonce")
    try:
        payload = request.app.state.integrity_decoder.decode(x_integrity_token)
        check_verdict(payload, x_nonce, settings)
    except AttestationError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
    return x_device_id
