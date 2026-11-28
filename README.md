# serve-ai-model

Face anti-spoofing API. It takes N cropped face images and returns, for each one, whether the face is **real** or **spoof**, using an OpenVINO IR model (`.xml` + `.bin`).

FastAPI + OpenVINO Runtime in one process. The model is loaded and compiled once at startup, and all images in a request run as one batch.

## API

| Method | Path          | Purpose                                         |
|--------|---------------|-------------------------------------------------|
| GET    | `/health`     | Liveness: process is up                         |
| GET    | `/ready`      | Readiness: model loaded (200) or not (503)      |
| POST   | `/v1/predict` | Classify 1..`MAX_IMAGES` images (multipart `files`) |
| GET    | `/docs`       | Interactive OpenAPI docs                        |

```bash
curl -F files=@face1.jpg -F files=@face2.jpg http://localhost:8000/v1/predict
```
```json
{
  "results": [
    {"filename": "face1.jpg", "label": "real",  "real_score": 0.93},
    {"filename": "face2.jpg", "label": "spoof", "real_score": 0.12}
  ],
  "model": "antispoof"
}
```
`label` is `real` when `real_score >= THRESHOLD`. Results are returned in upload order.

Errors: `400` undecodable image · `413` image larger than `MAX_IMAGE_BYTES` · `422` no files or more than `MAX_IMAGES` · `503` model not loaded.

## Run locally

```bash
uv sync
uv run python scripts/make_dummy_model.py models   # skip if you have the real model
MODEL_PATH=models/model.xml uv run uvicorn app.main:app --port 8000
```

## Run with Docker

```bash
docker build -t serve-ai-model .
docker run -p 8000:8000 -v "$PWD/models:/models:ro" serve-ai-model
```
The container runs as a non-root user and has a `HEALTHCHECK` on `/ready`. It runs one worker per container because each process loads its own copy of the model, so scale by adding replicas. In Kubernetes, point the liveness probe at `/health` and the readiness probe at `/ready`.

## Using the real model

1. Put `model.xml` and `model.bin` in `models/`, or mount them at `/models`.
2. Set the env vars below so they match how the model was trained. Preprocessing is the usual source of wrong predictions.

The model must take one NCHW image input (e.g. `[1,3,224,224]`) and return one `[N, num_classes]` output, either probabilities or logits. Softmax is applied automatically when the output contains logits. If the model can't be reshaped to a dynamic batch, the service falls back to running one image at a time.

## Configuration (environment variables)

| Variable           | Default                 | Description                                   |
|--------------------|-------------------------|-----------------------------------------------|
| `MODEL_PATH`       | `/models/model.xml`     | Path to the IR `.xml` (`.bin` alongside)      |
| `DEVICE`           | `CPU`                   | OpenVINO device (`CPU`, `GPU`, `AUTO`)        |
| `INPUT_SIZE`       | from model              | Override resize target (square)               |
| `MEAN`             | `[0.485,0.456,0.406]`   | Per-channel mean (applied after scaling to 0–1) |
| `STD`              | `[0.229,0.224,0.225]`   | Per-channel std                               |
| `COLOR_ORDER`      | `RGB`                   | `RGB` or `BGR` channel order fed to the model |
| `REAL_CLASS_INDEX` | `1`                     | Output column holding the "real" probability  |
| `THRESHOLD`        | `0.5`                   | `real_score >= THRESHOLD` → `real`            |
| `MAX_IMAGES`       | `10`                    | Max images per request                        |
| `MAX_IMAGE_BYTES`  | `5242880`               | Max size of a single image (bytes)            |

## Development

```bash
uv run pytest            # tests (a dummy model is generated automatically)
uv run ruff check . && uv run ruff format --check .
```
On each PR, CI runs lint and the tests, then builds the Docker image and smoke-tests it.

## Project layout

```
app/main.py         FastAPI app, lifespan model loading, routes
app/config.py       Env-driven settings
app/model.py        SpoofModel: OpenVINO load/compile + batched predict
app/preprocess.py   Image bytes -> normalized NCHW array
app/schemas.py      Response models
scripts/make_dummy_model.py   Tiny IR with the same contract, for dev/tests
```
