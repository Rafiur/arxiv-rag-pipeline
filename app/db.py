"""Engine and session plumbing.

Deliberately small: one cached engine, a transactional scope for the CLI and
batch work, and a per-request session for the API.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


@lru_cache
def get_engine(database_url: str | None = None) -> Engine:
    """One engine per URL, reused across calls.

    The pool is configured rather than left to defaults, because two of those
    defaults are liabilities here:

    * `pool_recycle` defaults to -1 — connections are never retired. Anything
      between the app and Postgres with an idle timeout (a proxy, a NAT table,
      the server itself) will drop them silently, and the application finds out
      as an error on a later query. Recycling under that horizon avoids it.
    * `pool_pre_ping` defaults to off. It costs a trivial round trip per checkout
      and turns a dropped connection into a transparent reconnect instead of a
      failed request. The ingest CLI can sit idle through a 240-second throttle
      backoff, which is exactly when a connection goes stale.

    Size and overflow are explicit so the connection ceiling is a stated number
    rather than a framework default nobody has looked at.
    """
    settings = get_settings()
    url = database_url or settings.database_url
    return create_engine(
        url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout,
        pool_recycle=settings.db_pool_recycle,
        pool_pre_ping=True,
    )


@lru_cache
def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(database_url), expire_on_commit=False)


@contextmanager
def session_scope(database_url: str | None = None) -> Iterator[Session]:
    """A transactional scope: commit on success, roll back on any exception.

    The connection goes back to the pool when the scope exits, so a caller that
    has slow non-database work to do afterwards should leave the scope first.
    """
    session = get_session_factory(database_url)()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_session(database_url: str | None = None) -> Iterator[Session]:
    """FastAPI dependency: one session per request.

    Deliberately not `session_scope`. The endpoints that use it only read, so
    there is nothing to commit, and closing the session rolls back whatever
    transaction a failed request left open.
    """
    session = get_session_factory(database_url)()
    try:
        yield session
    finally:
        session.close()
