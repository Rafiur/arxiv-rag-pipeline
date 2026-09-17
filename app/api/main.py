"""FastAPI application.

A factory plus a module-level `app`, because `docker-compose.yml` runs
`uvicorn app.api.main:app` while the tests want a fresh instance per case.
"""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app import __version__
from app.api import routes_ask, routes_health, routes_stats
from app.config import get_settings
from app.logging_conf import configure_logging, request_id_var

logger = logging.getLogger(__name__)

DESCRIPTION = """
Aggregations over a corpus of arXiv papers, computed in PostgreSQL.

Every figure under `/stats` comes from a `GROUP BY` against the database rather
than from recomputing over the arXiv feed.
"""


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    application = FastAPI(
        title="arxiv-rag-pipeline",
        version=__version__,
        description=DESCRIPTION,
    )

    @application.middleware("http")
    async def _request_id(request: Request, call_next):
        """Tag every log line from this request, and hand the id back.

        An inbound `X-Request-ID` is honoured so a caller can correlate across
        services; otherwise one is minted here.
        """
        incoming = request.headers.get("X-Request-ID")
        request_id = incoming or uuid.uuid4().hex[:12]
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = (time.perf_counter() - started) * 1000
            response.headers["X-Request-ID"] = request_id
            # Logged inside the try, so the context var is still set and this
            # line carries the request id like every other line from the request.
            logger.info(
                "%s %s -> %d",
                request.method,
                request.url.path,
                response.status_code,
                extra={
                    "http_method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round(elapsed_ms, 1),
                },
            )
            return response
        finally:
            request_id_var.reset(token)

    application.include_router(routes_health.router)
    application.include_router(routes_stats.router)
    application.include_router(routes_ask.router)

    @application.exception_handler(SQLAlchemyError)
    async def _database_error(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        """A database failure is a 503, not a 500 — the request was fine."""
        logger.error("database error on %s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(
            status_code=503,
            content={"detail": "database unavailable"},
        )

    @application.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        """Log the detail, return a plain message.

        Stack traces belong in the logs, not in a response body.
        """
        logger.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "internal server error"})

    @application.get("/", tags=["ops"])
    def root() -> dict[str, str]:
        return {
            "service": "arxiv-rag-pipeline",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
        }

    return application


app = create_app()
