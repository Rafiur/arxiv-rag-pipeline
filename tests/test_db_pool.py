"""Connection pool configuration.

Pool settings are the kind of thing that is invisible until it is an outage, so
the two that matter are pinned here rather than left to whatever SQLAlchemy
defaults to in a given release.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.db import get_engine


@pytest.fixture
def engine(tmp_path):
    """A fresh engine, bypassing the module-level cache."""
    get_engine.cache_clear()
    yield get_engine("postgresql+psycopg://u:p@localhost:1/none")
    get_engine.cache_clear()


def test_connections_are_recycled(engine):
    """SQLAlchemy defaults to -1: never recycle.

    Proxies, NAT tables and server idle timeouts all drop long-lived connections
    without telling the client, which then discovers it as a failed query.
    """
    assert engine.pool._recycle > 0
    assert engine.pool._recycle <= 3600


def test_connections_are_checked_before_use(engine):
    """Turns a dropped connection into a transparent reconnect, not an error."""
    assert engine.pool._pre_ping is True


def test_the_connection_ceiling_is_explicit(engine):
    settings = Settings(_env_file=None)

    assert engine.pool.size() == settings.db_pool_size
    assert engine.pool._max_overflow == settings.db_max_overflow


def test_checkout_times_out_rather_than_hanging(engine):
    """A request queued behind a drained pool is one the client has abandoned."""
    assert engine.pool._timeout > 0


def test_the_ceiling_fits_within_postgres_default_max_connections():
    """15 per process against a 100-connection server leaves room for six workers.

    Not a law, but the arithmetic should be deliberate rather than accidental.
    """
    settings = Settings(_env_file=None)
    per_process = settings.db_pool_size + settings.db_max_overflow

    assert per_process * 6 <= 100 - 3  # 3 reserved for superuser


def test_pool_settings_are_configurable(monkeypatch):
    monkeypatch.setenv("DB_POOL_SIZE", "11")
    monkeypatch.setenv("DB_POOL_RECYCLE", "60")

    settings = Settings()

    assert settings.db_pool_size == 11
    assert settings.db_pool_recycle == 60
