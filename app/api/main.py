"""FastAPI application.

A factory plus a module-level `app`, because `docker-compose.yml` runs
`uvicorn app.api.main:app` while the tests want a fresh instance per case.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from starlette.concurrency import run_in_threadpool

from app import __version__
from app.api import routes_ask, routes_health, routes_stats
from app.api.middleware import RequestContextMiddleware
from app.config import get_settings
from app.db import get_engine
from app.logging_conf import configure_logging
from app.rag.answerer import preload_models

logger = logging.getLogger(__name__)

DESCRIPTION = """
Aggregations over a corpus of arXiv papers, computed in PostgreSQL, and grounded
question answering over the same corpus.

Every figure under `/stats` comes from a `GROUP BY` against the database rather
than from recomputing over the arXiv feed. `POST /ask` retrieves, reranks, and
either answers from the papers it found or says it cannot.
"""

# The failures that mean "the database is not available right now": the server
# is unreachable or dropped the connection, or every pooled connection is busy.
# Other SQLAlchemy errors (a bad statement, a violated constraint) are bugs in
# this service and are left to surface as 500s, where they will be noticed.
_DATABASE_UNAVAILABLE = (OperationalError, InterfaceError, PoolTimeoutError)


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    if get_settings().rag_preload_models:
        # Seconds of blocking work; kept off the event loop so startup stays
        # responsive to signals.
        await run_in_threadpool(preload_models)
    yield
    get_engine().dispose()


async def _database_unavailable(request: Request, exc: Exception) -> JSONResponse:
    """A database outage is a 503, not a 500 — the request was fine."""
    logger.error("database unavailable on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": "database unavailable"})


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    application = FastAPI(
        title="arxiv-rag-pipeline",
        version=__version__,
        description=DESCRIPTION,
        lifespan=_lifespan,
    )

    # Tags every log line with a request id, logs each request once, and turns
    # an unhandled exception into a plain 500 that still carries the id.
    application.add_middleware(RequestContextMiddleware)

    for error in _DATABASE_UNAVAILABLE:
        application.add_exception_handler(error, _database_unavailable)

    application.include_router(routes_health.router)
    application.include_router(routes_stats.router)
    application.include_router(routes_ask.router)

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
