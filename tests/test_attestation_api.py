import fakeredis
import pytest
import redis
from fastapi.testclient import TestClient

import app.main as main
from app.attestation import AttestationError
from app.config import get_settings
from tests.attestation_helpers import PACKAGE, valid_payload
from tests.helpers import make_image_bytes


class FakeDecoder:
    """Token format for tests: '<nonce>' -> valid payload, 'bad-device:<nonce>' -> failing device
    verdict, 'google-down' -> Play Integrity API unavailable."""

    def decode(self, token):
        if token == "google-down":
            raise AttestationError(503, "attestation service unavailable")
        if token.startswith("bad-device:"):
            payload = valid_payload(token.split(":", 1)[1])
            payload["deviceIntegrity"]["deviceRecognitionVerdict"] = []
            return payload
        return valid_payload(token)


@pytest.fixture
def fake_redis():
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def client(dummy_model_path, monkeypatch, fake_redis):
    monkeypatch.setenv("MODEL_PATH", str(dummy_model_path))
    monkeypatch.setenv("ANDROID_PACKAGE_NAME", PACKAGE)
    monkeypatch.setattr(main, "build_redis", lambda url: fake_redis)
    monkeypatch.setattr(main, "build_integrity_decoder", lambda s: FakeDecoder())
    get_settings.cache_clear()
    with TestClient(main.app) as c:
        yield c
    get_settings.cache_clear()


def get_nonce(client, device="dev1"):
    resp = client.post("/v1/nonce", json={"device_id": device})
    assert resp.status_code == 200
    assert resp.json()["expires_in"] == 300
    return resp.json()["nonce"]


def predict(client, device="dev1", nonce=None, token=None):
    headers = {"X-Device-Id": device, "X-Nonce": nonce or "", "X-Integrity-Token": token or ""}
    headers = {k: v for k, v in headers.items() if v}
    files = [("files", ("a.jpg", make_image_bytes(), "image/jpeg"))]
    return client.post("/v1/predict", headers=headers, files=files)


def test_full_flow_succeeds(client):
    nonce = get_nonce(client)
    resp = predict(client, nonce=nonce, token=nonce)
    assert resp.status_code == 200, resp.text
    assert len(resp.json()["results"]) == 1


def test_missing_headers_rejected(client):
    assert predict(client).status_code == 401
    nonce = get_nonce(client)
    assert predict(client, nonce=nonce).status_code == 401  # no token


def test_unknown_nonce_rejected(client):
    assert predict(client, nonce="made-up", token="made-up").status_code == 401


def test_nonce_cannot_be_replayed(client):
    nonce = get_nonce(client)
    assert predict(client, nonce=nonce, token=nonce).status_code == 200
    assert predict(client, nonce=nonce, token=nonce).status_code == 401


def test_nonce_from_another_device_rejected(client):
    nonce = get_nonce(client, device="dev1")
    assert predict(client, device="dev2", nonce=nonce, token=nonce).status_code == 401


def test_failed_device_verdict_forbidden(client):
    nonce = get_nonce(client)
    resp = predict(client, nonce=nonce, token=f"bad-device:{nonce}")
    assert resp.status_code == 403
    assert "device integrity" in resp.json()["detail"]


def test_token_for_different_nonce_forbidden(client):
    nonce, other = get_nonce(client), get_nonce(client)
    assert predict(client, nonce=nonce, token=other).status_code == 403


def test_google_unavailable(client):
    nonce = get_nonce(client)
    assert predict(client, nonce=nonce, token="google-down").status_code == 503


@pytest.mark.parametrize("device", ["", "has space", "x" * 129, "semi;colon"])
def test_invalid_device_id_rejected(client, device):
    assert client.post("/v1/nonce", json={"device_id": device}).status_code == 422


def test_ready_checks_redis(client, fake_redis, monkeypatch):
    assert client.get("/ready").status_code == 200

    def down():
        raise redis.ConnectionError("down")

    monkeypatch.setattr(fake_redis, "ping", down)
    assert client.get("/ready").status_code == 503


def test_redis_down_returns_503(client, fake_redis, monkeypatch):
    def down(*a, **kw):
        raise redis.ConnectionError("down")

    monkeypatch.setattr(fake_redis, "set", down)
    monkeypatch.setattr(fake_redis, "getdel", down)
    assert client.post("/v1/nonce", json={"device_id": "dev1"}).status_code == 503
    assert predict(client, nonce="n", token="n").status_code == 503


def test_nonce_endpoint_disabled_when_attestation_off(dummy_model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(dummy_model_path))
    monkeypatch.setenv("ATTESTATION_ENABLED", "false")
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    get_settings.cache_clear()
    with TestClient(main.app) as c:
        assert c.post("/v1/nonce", json={"device_id": "dev1"}).status_code == 404
        assert predict(c).status_code == 200
    get_settings.cache_clear()
