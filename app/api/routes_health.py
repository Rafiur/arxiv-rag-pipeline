"""Liveness and corpus summary."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Response, status
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError

from app import __version__
from app.api.deps import SessionDep, SettingsDep
from app.models import Paper, PaperEmbedding
from app.schemas import HealthResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ops"])


@router.get("/health", response_model=HealthResponse)
def health(session: SessionDep, settings: SettingsDep, response: Response) -> HealthResponse:
    """Report database reachability and what is stored.

    Returns **503** when the database is unreachable. A 200 carrying
    `"database": "down"` would be a health check that never fails, which is worse
    than having none.
    """
    try:
        # An actual round trip. Holding a session object proves nothing about
        # whether Postgres is still answering.
        session.execute(text("SELECT 1"))
        papers = session.scalar(select(func.count()).select_from(Paper)) or 0
        embedded = session.scalar(select(func.count()).select_from(PaperEmbedding)) or 0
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
