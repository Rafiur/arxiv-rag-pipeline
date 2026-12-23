"""The migrations and the models describe the same database.

Two separate descriptions of a schema drift apart silently: a column added to a
model but not migrated works in tests built with `create_all` and fails in
production; an index created in a migration but not declared on the model is
dropped by the next autogenerate. These tests make either a failing build.
"""

from __future__ import annotations

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text

from app.models import Base

from .dbfixtures import TABLES, alembic_config

pytestmark = pytest.mark.integration


def test_the_models_match_the_migrated_schema(database_url):
    """Autogenerate against a freshly migrated database must find nothing to do."""
    engine = create_engine(database_url)
    try:
        with engine.connect() as connection:
            context = MigrationContext.configure(connection, opts={"compare_type": True})
            differences = compare_metadata(context, Base.metadata)
    finally:
        engine.dispose()

    assert differences == []


def test_the_vector_index_is_hnsw_with_cosine_ops(database_url):
    """Retrieval orders by `<=>`; an index on any other operator class is never used."""
    engine = create_engine(database_url)
    try:
        with engine.connect() as connection:
            definition = connection.scalar(
                text("SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_paper_embeddings_hnsw'")
            )
    finally:
        engine.dispose()

    assert "USING hnsw" in definition
    assert "vector_cosine_ops" in definition


def test_the_migrations_reverse_cleanly_and_reapply(database_url):
    """`downgrade base` then `upgrade head` leaves a working schema behind."""
    config = alembic_config(database_url)
    engine = create_engine(database_url)
    try:
        command.downgrade(config, "base")
        assert not set(TABLES) & set(inspect(engine).get_table_names())

        command.upgrade(config, "head")
        assert set(TABLES) <= set(inspect(engine).get_table_names())
    finally:
        engine.dispose()
