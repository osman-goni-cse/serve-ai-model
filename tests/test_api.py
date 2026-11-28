import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app
from tests.helpers import make_image_bytes


@pytest.fixture(autouse=True)
def no_attestation(monkeypatch):
    # Prediction behaviour is tested here; attestation and rate limiting have their own tests.
    monkeypatch.setenv("ATTESTATION_ENABLED", "false")
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")


@pytest.fixture
def client(dummy_model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(dummy_model_path))
    monkeypatch.setenv("MAX_IMAGES", "3")
    monkeypatch.setenv("MAX_IMAGE_BYTES", "100000")
    get_settings.cache_clear()
    with TestClient(app) as c:  # runs lifespan -> loads model
        yield c
    get_settings.cache_clear()


def _files(*images):
    return [("files", (f"img{i}.jpg", data, "image/jpeg")) for i, data in enumerate(images)]


def test_ready(client):
    assert client.get("/ready").json() == {"status": "ready"}


def test_not_ready_without_model():
    app.state.model = None
    assert TestClient(app).get("/ready").status_code == 503


@pytest.mark.parametrize("n", [1, 3])
def test_predict_n_images(client, n):
    resp = client.post("/v1/predict", files=_files(*[make_image_bytes()] * n))
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "dummy_antispoof"
    assert len(body["results"]) == n
    for i, r in enumerate(body["results"]):
        assert r["filename"] == f"img{i}.jpg"
        assert r["label"] in {"real", "spoof"}
        assert 0.0 <= r["real_score"] <= 1.0
        assert (r["label"] == "real") == (r["real_score"] >= 0.5)


def test_labels_follow_threshold(dummy_model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(dummy_model_path))
    monkeypatch.setenv("THRESHOLD", "0.0")
    get_settings.cache_clear()
    with TestClient(app) as c:
        r = c.post("/v1/predict", files=_files(make_image_bytes())).json()["results"][0]
    get_settings.cache_clear()
    assert r["label"] == "real"


def test_no_files_rejected(client):
    assert client.post("/v1/predict").status_code == 422


def test_too_many_files_rejected(client):
    resp = client.post("/v1/predict", files=_files(*[make_image_bytes()] * 4))
    assert resp.status_code == 422


def test_too_large_file_rejected(client):
    resp = client.post("/v1/predict", files=_files(b"x" * 100001))
    assert resp.status_code == 413


def test_corrupt_image_rejected(client):
    resp = client.post("/v1/predict", files=_files(make_image_bytes(), b"not an image"))
    assert resp.status_code == 400
    assert "img1.jpg" in resp.json()["detail"]


def test_startup_fails_with_missing_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.xml"))
    get_settings.cache_clear()
    with pytest.raises(Exception, match="not found"), TestClient(app):
        pass
    get_settings.cache_clear()
