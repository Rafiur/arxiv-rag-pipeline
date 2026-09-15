"""Placeholder application so `docker compose up` is green from the infra stage on.

Stage 9 replaces this with the real app factory, settings wiring, middleware and
`/health`. It exists only so the `app` service has something to serve before the
API stage lands.
"""

from __future__ import annotations

from fastapi import FastAPI

from app import __version__

app = FastAPI(title="arxiv-rag-pipeline", version=__version__)


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "arxiv-rag-pipeline", "version": __version__, "status": "scaffold"}
