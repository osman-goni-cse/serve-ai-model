from fastapi.testclient import TestClient

from app.main import app


def test_health_returns_ok():
    # No lifespan (no `with`), so this works without a model: liveness != readiness.
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
