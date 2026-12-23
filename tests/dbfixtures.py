"""Database fixtures for the integration tests.

Integration tests run against a **separate database** on the same server, created
and migrated by the fixture. Two reasons for that rather than reusing the main one:

* `TRUNCATE` between tests would destroy a developer's ingested corpus, and
  re-fetching it costs real requests against a rate-limited API.
* Migrating a fresh database on every session proves the migration works from
  scratch — which is itself a requirement — rather than only proving it
  works against whatever state happens to be lying around.

When no server is reachable the fixtures skip, so `pytest` outside Docker stays
green without pretending the integration tests ran. CI sets
`REQUIRE_TEST_DATABASE=1`, which turns that skip into a failure: there, a missing
database means the job is misconfigured, and a quiet skip would be a green build
that tested nothing.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

TEST_DB_SUFFIX = "_test"

TABLES = (
    "papers",
    "authors",
    "categories",
    "paper_authors",
    "paper_categories",
    "paper_embeddings",
)


def _base_url() -> str:
    """Where the Postgres server is. Inside Docker this is `db`, outside `localhost`."""
    return os.environ.get(
        "TEST_DATABASE_URL",
        os.environ.get("DATABASE_URL", "postgresql+psycopg://arxiv:change-me@db:5432/arxiv"),
    )


# Only these mean "there is no Postgres here". Anything else — bad password, no
# permission to create databases — is a setup problem that should fail loudly.
_ABSENT_SERVER_SIGNS = (
    "could not connect",
    "connection refused",
    "could not translate host name",
    # psycopg 3 phrases a DNS failure its own way; without these two the
    # fixture raises instead of skipping when `pytest` runs outside Docker.
    "failed to resolve host",
    "getaddrinfo failed",
    "no such host",
    "timeout expired",
    "connection timed out",
    "name or service not known",
)


def _server_is_absent(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(sign in message for sign in _ABSENT_SERVER_SIGNS)


def _render(url) -> str:
    """`str(URL)` masks the password as `***`, which silently breaks auth."""
    return url.render_as_string(hide_password=False)


def _server_url(url: str) -> str:
    """The same server, but connected to the always-present `postgres` database."""
    return _render(make_url(url).set(database="postgres"))


def _test_url(url: str) -> str:
    parsed = make_url(url)
    return _render(parsed.set(database=f"{parsed.database}{TEST_DB_SUFFIX}"))


@pytest.fixture(scope="session")
def database_url() -> str:
    """A migrated, empty test database. Skips when no server is reachable."""
    base = _base_url()
    target = _test_url(base)
    name = make_url(target).database

    try:
        admin = create_engine(
            _server_url(base),
            isolation_level="AUTOCOMMIT",
            # Fail fast when nothing is listening: without this the default TCP
            # timeout makes "no database" take two minutes to decide.
            connect_args={"connect_timeout": 3},
        )
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
            conn.execute(text(f'CREATE DATABASE "{name}"'))
        admin.dispose()
    except OperationalError as exc:
        if not _server_is_absent(exc):
            # Reachable but refusing us — a misconfiguration, not an absent server.
            # Skipping here would make a broken setup look like a green suite.
            raise
        if os.environ.get("REQUIRE_TEST_DATABASE"):
            pytest.fail(f"REQUIRE_TEST_DATABASE is set but no Postgres is reachable: {exc}")
        pytest.skip(f"no Postgres reachable for integration tests: {exc}")

    _migrate(target)
    return target


def alembic_config(url: str) -> Config:
    """An Alembic config aimed at `url`, which `migrations/env.py` then honours."""
    config = Config("alembic.ini")
    config.set_main_option("script_location", "migrations")
    # configparser reads `%` as interpolation; a percent-encoded password needs escaping.
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


def _migrate(url: str) -> None:
    """Run the real Alembic migrations, not `create_all`.

    `create_all` would build the schema from the models and quietly pass even if
    the migration were broken — and "migrations so the schema is reproducible from
    scratch" is the thing being tested.
    """
    command.upgrade(alembic_config(url), "head")


@pytest.fixture
def db_session(database_url: str) -> Iterator[Session]:
    """A session against the test database, with every table emptied first."""
    engine = create_engine(database_url, pool_pre_ping=True)
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {', '.join(TABLES)} RESTART IDENTITY CASCADE"))

    factory = sessionmaker(bind=engine, expire_on_commit=False)
    session = factory()
    try:
        yield session
        session.commit()
    finally:
        session.close()
        engine.dispose()
