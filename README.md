# serve-ai-model

Face anti-spoofing API. It takes N cropped face images and returns, for each one, whether the face is **real** or **spoof**, using an OpenVINO IR model (`.xml` + `.bin`).

FastAPI + OpenVINO Runtime in one process. The model is loaded and compiled once at startup, and all images in a request run as one batch.

## API

| Method | Path          | Purpose                                         |
|--------|---------------|-------------------------------------------------|
| GET    | `/health`     | Liveness: process is up                         |
| GET    | `/ready`      | Readiness: model loaded and Redis reachable (200) or not (503) |
| POST   | `/v1/nonce`   | Issue a single-use nonce for app attestation    |
| POST   | `/v1/predict` | Classify 1..`MAX_IMAGES` images (multipart `files`), attested + rate limited |
| GET    | `/docs`       | Interactive OpenAPI docs                        |

```bash
curl -H "X-Device-Id: $DEVICE_ID" -H "X-Nonce: $NONCE" -H "X-Integrity-Token: $TOKEN" \
     -F files=@face1.jpg -F files=@face2.jpg http://localhost:8000/v1/predict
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

Errors: `400` undecodable image · `401` missing/invalid/reused nonce · `403` attestation failed · `413` image larger than `MAX_IMAGE_BYTES` · `422` no files or more than `MAX_IMAGES` · `429` rate limit reached · `503` model, Redis or Google unavailable.

## App attestation (Android, Google Play Integrity)

`/v1/predict` only accepts calls from your genuine app, installed from Google Play, on a genuine device.

```
App                                  API                          Google
 |-- POST /v1/nonce {device_id} ----->|  store nonce->device (TTL)
 |<-------------- {nonce} ------------|
 |-- IntegrityManager.requestIntegrityToken(nonce) ---------------->|
 |<------------------------------------------------- token --------|
 |-- POST /v1/predict + X-Device-Id, X-Nonce, X-Integrity-Token --->|
 |                                    |  consume nonce (single use, same device)
 |                                    |-- decodeIntegrityToken --->|
 |                                    |<-- verdicts ---------------|
 |                                    |  check nonce, package, cert, PLAY_RECOGNIZED,
 |<------------- results -------------|  MEETS_DEVICE_INTEGRITY, freshness
```

**Android client**
- `device_id`: use `Settings.Secure.ANDROID_ID`. It's stable across reinstalls (resets on factory reset), and the per-device rate limit is keyed on it.
- Use a *classic* Play Integrity request: `IntegrityTokenRequest.builder().setNonce(nonce)`. Get a new nonce for every predict call. Each nonce works once and expires after `NONCE_TTL_SECONDS`.
- **Retrying:** a nonce is used up as soon as `/v1/predict` checks it, even if the call then fails (for example a `503` while Google is unavailable). This keeps a nonce from ever being replayed. Before any retry, get a new nonce and a new integrity token. Back off on `503` so you don't burn Play Integrity quota during an outage.

**Server setup**
1. In Play Console, link a Google Cloud project to the app and enable the Play Integrity API.
2. Create a service account in that project, download its JSON key, and put it at `secrets/play-integrity.json`.
3. Copy `.env.example` to `.env`, then set `ANDROID_PACKAGE_NAME` and (recommended) `ANDROID_CERT_SHA256_DIGESTS`. The digest values are listed in Play Console under *App integrity → App signing*.
4. Run `docker compose up --build`.

Redis stores only short-lived data, so persistence is off. Memory is capped at `REDIS_MAXMEMORY` (default `256mb`, roughly a million outstanding nonces). When the cap is reached, Redis evicts the keys closest to expiry first, so a flood of `/v1/nonce` calls can't take the server down. For a managed Redis, set the same `maxmemory` and `maxmemory-policy volatile-ttl`.

For local development without a device, set `ATTESTATION_ENABLED=false`.

## Rate limiting

Each device (`X-Device-Id`, verified by attestation) can call `/v1/predict` **5 times per rolling 24 hours** by default. A slot frees up exactly 24h after the call that used it.

- Successful responses include `X-RateLimit-Limit` and `X-RateLimit-Remaining`.
- Over the limit, the API returns `429` with `Retry-After` (seconds until the next slot frees up).
- Calls rejected for bad input (`400`/`413`/`422`) or failed by a server error don't count.
- Counters are kept in Redis, so the limit holds across all replicas.

**Changing the limit** (e.g. a client wants 10 per day) only needs an env change and a restart, no code change:
```bash
RATE_LIMIT_REQUESTS=10          # calls allowed per window
RATE_LIMIT_WINDOW_SECONDS=86400 # window length (86400 = 24h, 3600 = 1h)
```
The new limit applies straight away to calls already made: lowering it can block a device right away, and raising it frees slots right away.

### Nonce endpoint limit

`/v1/nonce` has to be open (the app calls it before it can attest), so it's limited **per client IP** instead: 60 nonces per 60 seconds by default. That's generous on purpose, because many mobile users can share one carrier IP. Over the limit it returns `429` with `Retry-After`.

**Behind a load balancer or reverse proxy**, set `FORWARDED_ALLOW_IPS` to the proxy's address(es), e.g. `FORWARDED_ALLOW_IPS=10.0.0.0/8`. Uvicorn then takes the real client IP from `X-Forwarded-For`. Without it, every request appears to come from the proxy and all users share one limit. `X-Forwarded-For` is ignored from any other source, so clients can't spoof their IP.

Rate-limit counters are always kept longer than nonces (at least `NONCE_TTL_SECONDS` + 60s). Because Redis evicts the keys closest to expiry first, a nonce flood that fills memory pushes out nonces and never the counters.

## Run locally

```bash
uv sync
uv run python scripts/make_dummy_model.py models   # skip if you have the real model
ATTESTATION_ENABLED=false RATE_LIMIT_ENABLED=false MODEL_PATH=models/model.xml uv run uvicorn app.main:app --port 8000
```

## Run with Docker

```bash
cp .env.example .env          # then edit
docker compose up --build     # API + Redis
```
Or run without attestation and rate limiting (no Redis or Google needed):
```bash
docker build -t serve-ai-model .
docker run -p 8000:8000 -e ATTESTATION_ENABLED=false -e RATE_LIMIT_ENABLED=false -v "$PWD/models:/models:ro" serve-ai-model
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
| `REDIS_URL`        | `redis://localhost:6379/0` | Redis for nonces and rate limits           |
| `RATE_LIMIT_ENABLED` | `true`                | Enforce per-device limit on `/v1/predict`     |
| `RATE_LIMIT_REQUESTS` | `5`                  | Calls allowed per device per window           |
| `RATE_LIMIT_WINDOW_SECONDS` | `86400`        | Rolling window length in seconds              |
| `NONCE_RATE_LIMIT_REQUESTS` | `60`           | Nonces per client IP per window               |
| `NONCE_RATE_LIMIT_WINDOW_SECONDS` | `60`     | Nonce limit window in seconds                 |
| `FORWARDED_ALLOW_IPS` | `127.0.0.1,::1`      | Proxies trusted for `X-Forwarded-For` (uvicorn) |
| `ATTESTATION_ENABLED` | `true`               | Require Play Integrity attestation on `/v1/predict` |
| `ANDROID_PACKAGE_NAME` | — (required if enabled) | App package name                        |
| `ANDROID_CERT_SHA256_DIGESTS` | `[]`         | Allowed signing-cert digests; empty = don't check |
| `REQUIRED_DEVICE_VERDICTS` | `["MEETS_DEVICE_INTEGRITY"]` | Device verdicts that must be present |
| `REQUIRE_LICENSED` | `false`                 | Also require `appLicensingVerdict=LICENSED`   |
| `NONCE_TTL_SECONDS` | `300`                  | Nonce lifetime                                |
| `INTEGRITY_MAX_AGE_SECONDS` | `300`          | Max age of the integrity token                |
| `GOOGLE_APPLICATION_CREDENTIALS` | —         | Service-account JSON path for the Play Integrity API |

## Development

```bash
uv run pytest            # tests (a dummy model is generated automatically)
uv run ruff check . && uv run ruff format --check .
```
On each PR, CI runs lint and the tests, then builds the Docker image and smoke-tests it.

## Project layout

```
app/main.py         FastAPI app, lifespan model loading, routes
app/attestation.py  Nonces + Play Integrity verification
app/rate_limit.py   Per-device sliding-window rate limiter (Redis + Lua)
app/config.py       Env-driven settings
app/model.py        SpoofModel: OpenVINO load/compile + batched predict
app/preprocess.py   Image bytes -> normalized NCHW array
app/schemas.py      Response models
scripts/make_dummy_model.py   Tiny IR with the same contract, for dev/tests
```
