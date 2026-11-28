from fastapi import FastAPI

app = FastAPI(title="Face Anti-Spoofing API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe: the process is up."""
    return {"status": "ok"}
