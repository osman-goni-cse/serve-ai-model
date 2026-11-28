from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Service configuration, read from environment variables (case-insensitive)."""

    # Model
    model_path: Path = Path("/models/model.xml")
    device: str = "CPU"

    # Preprocessing (must match how the model was trained)
    input_size: int | None = Field(default=None, gt=0, description="Overrides model input size")
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    color_order: Literal["RGB", "BGR"] = "RGB"

    # Postprocessing
    real_class_index: int = Field(default=1, ge=0)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    # Request limits
    max_images: int = Field(default=10, gt=0)
    max_image_bytes: int = Field(default=5 * 1024 * 1024, gt=0)

    # Redis (nonces, rate limiting)
    redis_url: str = "redis://localhost:6379/0"

    # App attestation (Google Play Integrity). Credentials for Google's decode API come from
    # Application Default Credentials (GOOGLE_APPLICATION_CREDENTIALS or workload identity).
    attestation_enabled: bool = True
    nonce_ttl_seconds: int = Field(default=300, gt=0)
    android_package_name: str | None = None
    android_cert_sha256_digests: list[str] = []  # empty = don't check signing cert
    required_device_verdicts: list[str] = ["MEETS_DEVICE_INTEGRITY"]
    require_licensed: bool = False
    integrity_max_age_seconds: int = Field(default=300, gt=0)

    # Per-device rate limiting on /v1/predict (rolling window). Change via env, no code change.
    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=5, gt=0)
    rate_limit_window_seconds: int = Field(default=86400, gt=0)
    # Per-client-IP limit on /v1/nonce (applies when rate limiting and attestation are on).
    # Generous by default: many mobile users can share one carrier IP.
    nonce_rate_limit_requests: int = Field(default=60, gt=0)
    nonce_rate_limit_window_seconds: int = Field(default=60, gt=0)

    model_config = {"protected_namespaces": ()}

    @model_validator(mode="after")
    def attestation_needs_package(self) -> "Settings":
        if self.attestation_enabled and not self.android_package_name:
            raise ValueError("ANDROID_PACKAGE_NAME is required when ATTESTATION_ENABLED=true")
        return self

    @field_validator("std")
    @classmethod
    def std_must_be_positive(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(s <= 0 for s in v):
            raise ValueError("std values must be > 0")
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
