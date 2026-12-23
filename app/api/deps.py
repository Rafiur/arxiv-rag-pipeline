"""Shared FastAPI dependencies.

Everything a route needs from outside itself arrives through one of these, so a
test replaces it with `app.dependency_overrides` instead of patching a module.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import get_session
from app.rag.answerer import Answerer


def session_dependency() -> Iterator[Session]:
    """Indirection so tests can override the database without touching routes."""
    yield from get_session()


@lru_cache(maxsize=1)
def get_answerer() -> Answerer:
    """One answerer per process.

    It holds the LLM client, whose connection pool is worth keeping, and it is
    stateless between questions, so there is nothing to gain from a fresh one
    per request.
    """
    return Answerer()


SessionDep = Annotated[Session, Depends(session_dependency)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
AnswererDep = Annotated[Answerer, Depends(get_answerer)]
