"""Liveness and readiness.

Two endpoints because they answer different questions. `/livez` asks "is this
process able to serve a request at all" and touches nothing else, so an
orchestrator restarting on it never restarts a healthy process over a database
blip. `/health` asks "can this instance do its job" and therefore does a real
round trip to Postgres.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from app import __version__
from app.api.deps import SessionDep, SettingsDep
from app.models import Paper
from app.rag.indexer import count_current
from app.schemas import HealthResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ops"])


@router.get("/livez")
def livez() -> dict[str, str]:
    """Liveness: the process is up. Deliberately checks no dependency."""
    return {"status": "ok"}


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthResponse}},
)
def health(session: SessionDep, settings: SettingsDep, response: Response) -> HealthResponse:
    """Readiness: database reachability, and what is stored.

    Returns **503** when the database is unreachable. A 200 carrying
    `"database": "down"` would be a health check that never fails, which is worse
    than having none.
    """
    try:
        # Real queries, so this is an actual round trip. Holding a session object
        # proves nothing about whether Postgres is still answering.
        papers = session.scalar(select(func.count()).select_from(Paper)) or 0
        embedded = count_current(session, settings.embedding_model)
    except SQLAlchemyError as exc:
        logger.warning("health check failed: %s", exc)
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="degraded",
            database="down",
            papers=0,
            embedded=0,
            awaiting_embedding=0,
            embedding_model=settings.embedding_model,
            version=__version__,
        )

    return HealthResponse(
        status="ok",
        database="up",
        papers=papers,
        embedded=embedded,
        awaiting_embedding=papers - embedded,
        embedding_model=settings.embedding_model,
        version=__version__,
    )
