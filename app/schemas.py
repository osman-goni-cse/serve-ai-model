from typing import Literal

from pydantic import BaseModel, Field

from app.attestation import DEVICE_ID_PATTERN


class NonceRequest(BaseModel):
    device_id: str = Field(pattern=DEVICE_ID_PATTERN, description="Android ANDROID_ID")


class NonceResponse(BaseModel):
    nonce: str
    expires_in: int = Field(description="Seconds until the nonce expires")


class Prediction(BaseModel):
    filename: str | None
    label: Literal["real", "spoof"]
    real_score: float = Field(ge=0.0, le=1.0, description="Probability that the face is real")


class PredictResponse(BaseModel):
    results: list[Prediction]
    model: str
