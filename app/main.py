import logging
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
import redis
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse

from app.attestation import NonceStore, PlayIntegrityDecoder
from app.config import Settings, get_settings
from app.model import SpoofModel
from app.preprocess import InvalidImageError, preprocess
from app.rate_limit import RateLimiter, enforce_nonce_rate_limit, enforce_rate_limit
from app.schemas import NonceRequest, NonceResponse, Prediction, PredictResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def build_redis(url: str) -> redis.Redis:
    return redis.Redis.from_url(url, decode_responses=True, socket_timeout=2)


def build_integrity_decoder(settings: Settings) -> PlayIntegrityDecoder:
    return PlayIntegrityDecoder(settings.android_package_name)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load everything once per process. If anything fails, startup fails (fail fast).
    settings = get_settings()
    app.state.settings = settings
    app.state.redis = None
    app.state.rate_limiter = None
    app.state.nonce_rate_limiter = None
    app.state.model = SpoofModel(settings.model_path, settings.device, settings.real_class_index)
    if settings.attestation_enabled:
        app.state.integrity_decoder = build_integrity_decoder(settings)
    # Redis last, so a failure above doesn't leave a client open.
    if settings.attestation_enabled or settings.rate_limit_enabled:
        app.state.redis = build_redis(settings.redis_url)
    # Counters must outlive nonces so Redis' volatile-ttl eviction drops nonces first.
    counter_min_ttl = settings.nonce_ttl_seconds + 60
    if settings.rate_limit_enabled:
        app.state.rate_limiter = RateLimiter(
            app.state.redis,
            settings.rate_limit_requests,
            settings.rate_limit_window_seconds,
            min_key_ttl=counter_min_ttl,
        )
    if settings.attestation_enabled:
        app.state.nonce_store = NonceStore(app.state.redis, settings.nonce_ttl_seconds)
        if settings.rate_limit_enabled:
            app.state.nonce_rate_limiter = RateLimiter(
                app.state.redis,
                settings.nonce_rate_limit_requests,
                settings.nonce_rate_limit_window_seconds,
                prefix="noncelimit",
                min_key_ttl=counter_min_ttl,
            )
    yield
    app.state.model = None
    if app.state.redis is not None:
        app.state.redis.close()


app = FastAPI(title="Face Anti-Spoofing API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe: the process is up."""
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request):
    """Readiness probe: the model is loaded and Redis (if used) is reachable."""
    not_ready = JSONResponse(
        {"status": "not ready"}, status_code=status.HTTP_503_SERVICE_UNAVAILABLE
    )
    if getattr(request.app.state, "model", None) is None:
        return not_ready
    if (client := getattr(request.app.state, "redis", None)) is not None:
        try:
            client.ping()
        except redis.RedisError:
            return not_ready
    return {"status": "ready"}


@app.post(
    "/v1/nonce", response_model=NonceResponse, dependencies=[Depends(enforce_nonce_rate_limit)]
)
def issue_nonce(request: Request, body: NonceRequest) -> NonceResponse:
    """Issue a single-use nonce for a Play Integrity request. Valid for NONCE_TTL_SECONDS."""
    settings = request.app.state.settings
    if not settings.attestation_enabled:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "attestation is disabled")
    try:
        nonce = request.app.state.nonce_store.issue(body.device_id)
    except redis.RedisError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "nonce store unavailable") from exc
    return NonceResponse(nonce=nonce, expires_in=settings.nonce_ttl_seconds)


@app.post("/v1/predict", response_model=PredictResponse)
def predict(
    request: Request,
    files: Annotated[list[UploadFile], File()],
    device_id: Annotated[str | None, Depends(enforce_rate_limit)],
) -> PredictResponse:
    """Classify each uploaded (cropped) face image as real or spoof.

    Requires X-Device-Id, X-Nonce and X-Integrity-Token headers when attestation is enabled.
    Limited to RATE_LIMIT_REQUESTS calls per device per RATE_LIMIT_WINDOW_SECONDS (429 after).
    """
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
