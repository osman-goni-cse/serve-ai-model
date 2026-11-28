import logging
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.model import SpoofModel
from app.preprocess import InvalidImageError, preprocess
from app.schemas import Prediction, PredictResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once per process. If it fails, startup fails (fail fast).
    settings = get_settings()
    app.state.settings = settings
    app.state.model = SpoofModel(settings.model_path, settings.device, settings.real_class_index)
    yield
    app.state.model = None


app = FastAPI(title="Face Anti-Spoofing API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe: the process is up."""
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request):
    """Readiness probe: the model is loaded and the service can accept traffic."""
    if getattr(request.app.state, "model", None) is None:
        return JSONResponse(
            {"status": "not ready"}, status_code=status.HTTP_503_SERVICE_UNAVAILABLE
        )
    return {"status": "ready"}


@app.post("/v1/predict", response_model=PredictResponse)
def predict(request: Request, files: Annotated[list[UploadFile], File()]) -> PredictResponse:
    """Classify each uploaded (cropped) face image as real or spoof."""
    model: SpoofModel | None = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "model not loaded")
    settings = request.app.state.settings

    if len(files) > settings.max_images:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, f"at most {settings.max_images} images allowed"
        )

    size = settings.input_size or model.input_size
    images = []
    for f in files:
        data = f.file.read(settings.max_image_bytes + 1)
        if len(data) > settings.max_image_bytes:
            raise HTTPException(
                status.HTTP_413_CONTENT_TOO_LARGE,
                f"{f.filename}: exceeds {settings.max_image_bytes} bytes",
            )
        try:
            images.append(preprocess(data, size, settings.mean, settings.std, settings.color_order))
        except InvalidImageError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{f.filename}: {exc}") from exc

    scores = model.predict(np.stack(images))
    results = [
        Prediction(
            filename=f.filename,
            label="real" if score >= settings.threshold else "spoof",
            real_score=round(score, 6),
        )
        for f, score in zip(files, scores, strict=True)
    ]
    logger.info("predicted %d image(s)", len(results))
    return PredictResponse(results=results, model=model.name)
