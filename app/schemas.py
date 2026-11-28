from typing import Literal

from pydantic import BaseModel, Field


class Prediction(BaseModel):
    filename: str | None
    label: Literal["real", "spoof"]
    real_score: float = Field(ge=0.0, le=1.0, description="Probability that the face is real")


class PredictResponse(BaseModel):
    results: list[Prediction]
    model: str
