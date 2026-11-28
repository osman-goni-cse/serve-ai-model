import fakeredis
import pytest
import redis
from fastapi.testclient import TestClient

import app.main as main
from app.config import get_settings
from app.rate_limit import RateLimiter
from tests.helpers import make_image_bytes

DAY = 86400


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def limiter(clock):
    return RateLimiter(fakeredis.FakeRedis(decode_responses=True), 5, DAY, clock=clock)


# ---- limiter


def test_allows_up_to_limit_then_blocks(limiter, clock):
    remaining = []
    for _ in range(5):
        r = limiter.acquire("dev1")
        assert r.allowed
        remaining.append(r.remaining)
        clock.t += 60
    assert remaining == [4, 3, 2, 1, 0]

    blocked = limiter.acquire("dev1")
    assert not blocked.allowed
    assert blocked.remaining == 0
    assert blocked.retry_after == DAY - 5 * 60  # until the first call leaves the window


def test_rolling_window_frees_oldest_call(limiter, clock):
    start = clock.t
    for i in range(5):
        clock.t = start + i * 3600  # one call per hour
        assert limiter.acquire("dev1").allowed

    clock.t = start + DAY - 1
    assert not limiter.acquire("dev1").allowed
    clock.t = start + DAY + 1  # first call has aged out, others haven't
    assert limiter.acquire("dev1").allowed
    assert not limiter.acquire("dev1").allowed


def test_blocked_calls_are_not_recorded(limiter, clock):
    start = clock.t
    for _ in range(5):
        limiter.acquire("dev1")
    for _ in range(10):
        clock.t += 60
        assert not limiter.acquire("dev1").allowed
    clock.t = start + DAY + 1
    assert limiter.acquire("dev1").remaining == 4  # hammering didn't extend the window


def test_retry_after_when_limit_lowered(clock):
    r = fakeredis.FakeRedis(decode_responses=True)
    old = RateLimiter(r, 5, DAY, clock=clock)
    for _ in range(5):
        assert old.acquire("dev1").allowed
        clock.t += 100
    new = RateLimiter(r, 2, DAY, clock=clock)
    blocked = new.acquire("dev1")
    assert not blocked.allowed
    clock.t += blocked.retry_after
    assert new.acquire("dev1").allowed  # Retry-After pointed at the slot that actually frees


def test_devices_are_independent(limiter):
    for _ in range(5):
        limiter.acquire("dev1")
    assert not limiter.acquire("dev1").allowed
    assert limiter.acquire("dev2").allowed


def test_release_gives_slot_back(limiter):
    results = [limiter.acquire("dev1") for _ in range(5)]
    limiter.release("dev1", results[-1].token)
    assert limiter.acquire("dev1").allowed
    assert not limiter.acquire("dev1").allowed


def test_key_expires_after_window(limiter):
    limiter.acquire("dev1")
    assert 0 < limiter._redis.ttl("ratelimit:dev1") <= DAY


def test_min_key_ttl_keeps_short_window_counters_alive(clock):
    r = fakeredis.FakeRedis(decode_responses=True)
    lim = RateLimiter(r, 5, 60, clock=clock, prefix="noncelimit", min_key_ttl=360)
    lim.acquire("1.2.3.4")
    assert 300 < r.ttl("noncelimit:1.2.3.4") <= 360
    # The window itself is still 60s
    for _ in range(4):
        lim.acquire("1.2.3.4")
    assert not lim.acquire("1.2.3.4").allowed
    clock.t += 61
    assert lim.acquire("1.2.3.4").allowed


def test_counters_outlive_nonces_in_app(attested_client):
    r = attested_client.app.state.redis
    n = nonce(attested_client).json()["nonce"]
    nonce_ttl = r.ttl(f"nonce:{n}")
    assert r.ttl("noncelimit:testclient") > nonce_ttl


@pytest.mark.parametrize("limit", [1, 3, 10])
def test_configurable_limit(clock, limit):
    lim = RateLimiter(fakeredis.FakeRedis(decode_responses=True), limit, DAY, clock=clock)
    assert sum(lim.acquire("dev1").allowed for _ in range(limit + 5)) == limit


def test_lowering_limit_applies_to_existing_calls(clock):
    r = fakeredis.FakeRedis(decode_responses=True)
    for _ in range(4):
        RateLimiter(r, 5, DAY, clock=clock).acquire("dev1")
    assert not RateLimiter(r, 3, DAY, clock=clock).acquire("dev1").allowed
    assert RateLimiter(r, 10, DAY, clock=clock).acquire("dev1").allowed


# ---- API


@pytest.fixture
def fake_redis():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def client(dummy_model_path, monkeypatch, fake_redis, clock):
    # Attestation off so X-Device-Id can be set directly; attestation has its own tests.
    monkeypatch.setenv("MODEL_PATH", str(dummy_model_path))
    monkeypatch.setenv("ATTESTATION_ENABLED", "false")
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "5")
    monkeypatch.setattr(main, "build_redis", lambda url: fake_redis)
    get_settings.cache_clear()
    with TestClient(main.app) as c:
        c.app.state.rate_limiter._clock = clock
        yield c
    get_settings.cache_clear()


def call(client, device="dev1", image=None):
    files = [("files", ("a.jpg", image or make_image_bytes(), "image/jpeg"))]
    headers = {"X-Device-Id": device} if device else {}
    return client.post("/v1/predict", headers=headers, files=files)


def test_sixth_call_gets_429(client, clock):
    for i in range(5):
        resp = call(client)
        assert resp.status_code == 200
        assert resp.headers["X-RateLimit-Limit"] == "5"
        assert resp.headers["X-RateLimit-Remaining"] == str(4 - i)
        clock.t += 10

    resp = call(client)
    assert resp.status_code == 429
    assert resp.headers["Retry-After"] == str(DAY - 50)
    assert resp.headers["X-RateLimit-Remaining"] == "0"
    assert "5 calls per 86400s" in resp.json()["detail"]


def test_allowed_again_after_window(client, clock):
    start = clock.t
    for _ in range(5):
        call(client)
    assert call(client).status_code == 429
    clock.t = start + DAY + 1
    assert call(client).status_code == 200


def test_other_device_unaffected(client):
    for _ in range(5):
        call(client, "dev1")
    assert call(client, "dev1").status_code == 429
    assert call(client, "dev2").status_code == 200


def test_invalid_upload_does_not_use_quota(client):
    for _ in range(10):
        assert call(client, image=b"not an image").status_code == 400
    resp = call(client)
    assert resp.status_code == 200
    assert resp.headers["X-RateLimit-Remaining"] == "4"


def test_device_id_required(client):
    assert call(client, device=None).status_code == 401


@pytest.mark.parametrize("device", ["has space", "a:b", "x" * 129])
def test_invalid_device_id_rejected_without_attestation(client, device, fake_redis):
    assert call(client, device=device).status_code in (401, 422)  # >128 chars fails the header
    assert fake_redis.keys("ratelimit:*") == []


def test_redis_down_returns_503(client, monkeypatch):
    def down(*a, **kw):
        raise redis.ConnectionError("down")

    monkeypatch.setattr(client.app.state.rate_limiter, "_script", down)
    assert call(client).status_code == 503


def test_limit_from_env(dummy_model_path, monkeypatch, fake_redis):
    monkeypatch.setenv("MODEL_PATH", str(dummy_model_path))
    monkeypatch.setenv("ATTESTATION_ENABLED", "false")
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "2")
    monkeypatch.setattr(main, "build_redis", lambda url: fake_redis)
    get_settings.cache_clear()
    with TestClient(main.app) as c:
        assert [call(c).status_code for _ in range(3)] == [200, 200, 429]
    get_settings.cache_clear()


def test_disabled(dummy_model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(dummy_model_path))
    monkeypatch.setenv("ATTESTATION_ENABLED", "false")
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    get_settings.cache_clear()
    with TestClient(main.app) as c:
        assert all(call(c, device=None).status_code == 200 for _ in range(7))
    get_settings.cache_clear()


def test_prefixes_keep_limits_separate(clock):
    r = fakeredis.FakeRedis(decode_responses=True)
    device = RateLimiter(r, 1, DAY, clock=clock)
    nonce = RateLimiter(r, 1, 60, clock=clock, prefix="noncelimit")
    assert device.acquire("same-id").allowed
    assert nonce.acquire("same-id").allowed  # different key space
    assert not device.acquire("same-id").allowed
    assert not nonce.acquire("same-id").allowed


# ---- /v1/nonce per-IP limit (attestation + rate limiting on)


@pytest.fixture
def attested_client(dummy_model_path, monkeypatch, fake_redis, clock):
    from tests.attestation_helpers import PACKAGE
    from tests.test_attestation_api import FakeDecoder

    monkeypatch.setenv("MODEL_PATH", str(dummy_model_path))
    monkeypatch.setenv("ANDROID_PACKAGE_NAME", PACKAGE)
    monkeypatch.setenv("NONCE_RATE_LIMIT_REQUESTS", "3")
    monkeypatch.setenv("NONCE_RATE_LIMIT_WINDOW_SECONDS", "60")
    monkeypatch.setattr(main, "build_redis", lambda url: fake_redis)
    monkeypatch.setattr(main, "build_integrity_decoder", lambda s: FakeDecoder())
    get_settings.cache_clear()
    with TestClient(main.app) as c:
        c.app.state.nonce_rate_limiter._clock = clock
        yield c
    get_settings.cache_clear()


def nonce(client, device="dev1"):
    return client.post("/v1/nonce", json={"device_id": device})


def test_nonce_limited_per_ip(attested_client, clock):
    for i in range(3):
        resp = nonce(attested_client, device=f"dev{i}")  # different devices, same IP
        assert resp.status_code == 200
        assert resp.headers["X-RateLimit-Limit"] == "3"
        assert resp.headers["X-RateLimit-Remaining"] == str(2 - i)

    resp = nonce(attested_client, device="dev9")
    assert resp.status_code == 429
    assert resp.headers["Retry-After"] == "60"
    assert len(attested_client.app.state.redis.keys("nonce:*")) == 3  # blocked call stored nothing

    clock.t += 61
    assert nonce(attested_client).status_code == 200


def test_nonce_limit_independent_of_predict_limit(attested_client):
    # Exhausting nonces for the IP must not touch the device's predict quota, and vice versa.
    n = nonce(attested_client).json()["nonce"]
    files = [("files", ("a.jpg", make_image_bytes(), "image/jpeg"))]
    headers = {"X-Device-Id": "dev1", "X-Nonce": n, "X-Integrity-Token": n}
    resp = attested_client.post("/v1/predict", headers=headers, files=files)
    assert resp.status_code == 200
    assert resp.headers["X-RateLimit-Limit"] == "5"
    assert resp.headers["X-RateLimit-Remaining"] == "4"


def test_nonce_unlimited_when_rate_limiting_disabled(attested_client, monkeypatch):
    monkeypatch.setattr(attested_client.app.state, "nonce_rate_limiter", None)
    assert all(nonce(attested_client).status_code == 200 for _ in range(10))
