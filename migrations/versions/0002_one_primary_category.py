"""Enforce at most one primary category per paper.

`paper_categories.is_primary` flags a paper's primary category, and until now
"exactly one row per paper carries it" was a convention kept by the ingest code.
A partial unique index makes the database refuse a second one, so a bug in a
future writer fails loudly instead of quietly double-counting a paper under
`primary_only=true`.

"At least one" is not enforced here: that needs a deferred constraint trigger,
and the parser already refuses to emit a record without a primary category.

Revision ID: 0002
Revises: 0001
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

INDEX_NAME = "uq_paper_categories_one_primary"


def upgrade() -> None:
    op.create_index(
        INDEX_NAME,
        "paper_categories",
        ["paper_id"],
        unique=True,
        postgresql_where=sa.text("is_primary"),
    )


def downgrade() -> None:
    op.drop_index(INDEX_NAME, table_name="paper_categories")
