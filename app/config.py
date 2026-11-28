from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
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

    model_config = {"protected_namespaces": ()}

    @field_validator("std")
    @classmethod
    def std_must_be_positive(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(s <= 0 for s in v):
            raise ValueError("std values must be > 0")
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
