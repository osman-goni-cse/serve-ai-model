from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings


@pytest.fixture(autouse=True)
def package_name(monkeypatch):
    monkeypatch.setenv("ANDROID_PACKAGE_NAME", "com.example.app")


def test_defaults():
    s = Settings()
    assert s.model_path == Path("/models/model.xml")
    assert s.device == "CPU"
    assert s.input_size is None
    assert s.color_order == "RGB"
    assert s.real_class_index == 1
    assert s.threshold == 0.5
    assert s.max_images == 10
    assert s.max_image_bytes == 5 * 1024 * 1024
    assert s.attestation_enabled is True
    assert s.required_device_verdicts == ["MEETS_DEVICE_INTEGRITY"]
    assert s.rate_limit_enabled is True
    assert s.rate_limit_requests == 5
    assert s.rate_limit_window_seconds == 86400
    assert s.nonce_rate_limit_requests == 60
    assert s.nonce_rate_limit_window_seconds == 60


def test_rate_limit_configurable(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "20")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "3600")
    s = Settings()
    assert (s.rate_limit_requests, s.rate_limit_window_seconds) == (20, 3600)


def test_attestation_requires_package_name(monkeypatch):
    monkeypatch.delenv("ANDROID_PACKAGE_NAME")
    with pytest.raises(ValidationError, match="ANDROID_PACKAGE_NAME"):
        Settings()
    monkeypatch.setenv("ATTESTATION_ENABLED", "false")
    assert Settings().android_package_name is None


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "/tmp/m.xml")
    monkeypatch.setenv("INPUT_SIZE", "128")
    monkeypatch.setenv("MEAN", "[0.5, 0.5, 0.5]")
    monkeypatch.setenv("STD", "[0.5, 0.5, 0.5]")
    monkeypatch.setenv("COLOR_ORDER", "BGR")
    monkeypatch.setenv("THRESHOLD", "0.8")
    monkeypatch.setenv("MAX_IMAGES", "3")
    s = Settings()
    assert s.model_path == Path("/tmp/m.xml")
    assert s.input_size == 128
    assert s.mean == (0.5, 0.5, 0.5)
    assert s.std == (0.5, 0.5, 0.5)
    assert s.color_order == "BGR"
    assert s.threshold == 0.8
    assert s.max_images == 3


@pytest.mark.parametrize(
    "name,value",
    [
        ("THRESHOLD", "1.5"),
        ("COLOR_ORDER", "RGBA"),
        ("MAX_IMAGES", "0"),
        ("STD", "[0, 1, 1]"),
        ("MEAN", "[0.5, 0.5]"),
        ("RATE_LIMIT_REQUESTS", "0"),
        ("RATE_LIMIT_WINDOW_SECONDS", "-1"),
        ("NONCE_RATE_LIMIT_REQUESTS", "0"),
    ],
)
def test_invalid_values_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings()
