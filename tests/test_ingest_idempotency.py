"""Integration tests for the upsert.

The headline behaviour: re-running ingestion must not duplicate rows, must
pick up changed papers, and must not crash on partial data.

These need a live Postgres. They skip when none is reachable — see
`tests/dbfixtures.py`.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.exc import IntegrityError

from app.arxiv.parser import PaperRecord, content_hash
from app.ingest import pipeline
from app.ingest.pipeline import upsert_records
from app.models import (
    Author,
    Category,
    Paper,
    PaperAuthor,
    PaperCategory,
    PaperEmbedding,
)

pytestmark = pytest.mark.integration

PUBLISHED = datetime(2024, 1, 15, 10, 0, tzinfo=UTC)
UPDATED = datetime(2024, 2, 20, 11, 30, tzinfo=UTC)


def record(
    arxiv_id: str = "2401.12345",
    *,
    title: str = "A Title",
    abstract: str = "An abstract.",
    authors: list[str] | None = None,
    categories: list[str] | None = None,
    primary: str = "cs.LG",
    version: int = 1,
    updated: datetime = UPDATED,
    doi: str | None = None,
    journal_ref: str | None = None,
) -> PaperRecord:
    return PaperRecord(
        arxiv_id=arxiv_id,
        version=version,
        title=title,
        abstract=abstract,
        primary_category=primary,
        categories=categories if categories is not None else [primary],
        authors=authors if authors is not None else ["Ada Lovelace"],
        published_at=PUBLISHED,
        updated_at=updated,
        doi=doi,
        journal_ref=journal_ref,
        comment=None,
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}v{version}",
        content_hash=content_hash(title, abstract),
    )


def count(session, model) -> int:
    return session.scalar(select(func.count()).select_from(model)) or 0


def give_embedding(session, arxiv_id: str) -> None:
    """Stand in for the reindex step so staleness can be observed."""
    paper_id = session.scalar(select(Paper.id).where(Paper.arxiv_id == arxiv_id))
    session.add(
        PaperEmbedding(
            paper_id=paper_id,
            embedding=[0.0] * 384,
            model="test-model",
            source_hash=session.scalar(
                select(Paper.content_hash).where(Paper.arxiv_id == arxiv_id)
            ),
        )
    )
    session.flush()


# --- the headline behaviour -------------------------------------------------


def test_first_ingest_stores_everything(db_session):
    stats = upsert_records(db_session, [record(), record("2401.00002")])

    assert stats.inserted == 2
    assert stats.updated == 0
    assert count(db_session, Paper) == 2


def test_reingesting_identical_records_changes_nothing(db_session):
    """The core requirement: re-fetching must not duplicate rows."""
    records = [record(), record("2401.00002"), record("2401.00003")]
    upsert_records(db_session, records)
    db_session.commit()

    stats = upsert_records(db_session, records)

    assert stats.inserted == 0
    assert stats.updated == 0
    assert stats.unchanged == 3
    assert count(db_session, Paper) == 3
    assert count(db_session, PaperAuthor) == 3
    assert count(db_session, PaperCategory) == 3


def test_reingesting_ten_times_is_still_three_rows(db_session):
    records = [record(), record("2401.00002"), record("2401.00003")]
    for _ in range(10):
        upsert_records(db_session, records)
        db_session.commit()

    assert count(db_session, Paper) == 3


def test_first_seen_at_survives_later_revisions(db_session):
    """`first_seen_at` is ours, not arXiv's, so a revision must not reset it."""
    upsert_records(db_session, [record()])
    db_session.commit()
    original = db_session.scalar(select(Paper.first_seen_at))

    upsert_records(
        db_session, [record(title="A Revised Title", updated=UPDATED + timedelta(days=1))]
    )
    db_session.commit()

    assert db_session.scalar(select(Paper.first_seen_at)) == original


# --- change detection -------------------------------------------------------


def test_a_revised_paper_is_updated_not_duplicated(db_session):
    upsert_records(db_session, [record()])
    db_session.commit()

    stats = upsert_records(
        db_session,
        [record(title="A Much Better Title", version=2, updated=UPDATED + timedelta(days=5))],
    )
    db_session.commit()

    assert stats.updated == 1
    assert stats.inserted == 0
    assert count(db_session, Paper) == 1
    paper = db_session.scalar(select(Paper))
    assert paper.title == "A Much Better Title"
    assert paper.version == 2


def test_changed_text_invalidates_the_embedding(db_session):
    """This is what makes re-indexing incremental instead of a full re-embed."""
    upsert_records(db_session, [record()])
    db_session.commit()
    give_embedding(db_session, "2401.12345")
    db_session.commit()
    assert count(db_session, PaperEmbedding) == 1

    stats = upsert_records(
        db_session,
        [record(abstract="A completely rewritten abstract.", updated=UPDATED + timedelta(days=1))],
    )
    db_session.commit()

    assert stats.embeddings_invalidated == 1
    assert count(db_session, PaperEmbedding) == 0


def test_metadata_only_revision_keeps_the_embedding(db_session):
    """A new `updated_at` with unchanged text must not trigger a re-embed.

    Otherwise every metadata touch upstream costs a full re-encode of the paper.
    """
    upsert_records(db_session, [record()])
    db_session.commit()
    give_embedding(db_session, "2401.12345")
    db_session.commit()

    stats = upsert_records(
        db_session,
        [record(journal_ref="J. Mach. Learn. 1 (2024)", updated=UPDATED + timedelta(days=1))],
    )
    db_session.commit()

    assert stats.updated == 1
    assert stats.embeddings_invalidated == 0
    assert count(db_session, PaperEmbedding) == 1
    assert db_session.scalar(select(Paper.journal_ref)) == "J. Mach. Learn. 1 (2024)"


def test_only_the_changed_paper_loses_its_embedding(db_session):
    upsert_records(db_session, [record(), record("2401.00002")])
    db_session.commit()
    give_embedding(db_session, "2401.12345")
    give_embedding(db_session, "2401.00002")
    db_session.commit()

    upsert_records(
        db_session,
        [
            record(abstract="rewritten", updated=UPDATED + timedelta(days=1)),
            record("2401.00002"),
        ],
    )
    db_session.commit()

    remaining = db_session.scalars(select(PaperEmbedding.paper_id)).all()
    survivor = db_session.scalar(select(Paper.id).where(Paper.arxiv_id == "2401.00002"))
    assert remaining == [survivor]


# --- authors ----------------------------------------------------------------


def test_author_spelling_variants_collapse_to_one_row(db_session):
    """arXiv has no author identifiers, so `name_key` is the whole identity model."""
    upsert_records(
        db_session,
        [
            record("2401.00001", authors=["Y. LeCun"]),
            record("2401.00002", authors=["Y.  LeCun"]),
            record("2401.00003", authors=["y lecun"]),
        ],
    )
    db_session.commit()

    assert count(db_session, Author) == 1
    assert count(db_session, PaperAuthor) == 3


def test_author_order_is_preserved(db_session):
    upsert_records(db_session, [record(authors=["First Author", "Second Author", "Third Author"])])
    db_session.commit()

    rows = (
        db_session.execute(
            select(Author.full_name)
            .join(PaperAuthor, PaperAuthor.author_id == Author.id)
            .order_by(PaperAuthor.position)
        )
        .scalars()
        .all()
    )

    assert rows == ["First Author", "Second Author", "Third Author"]


def test_a_repeated_author_on_one_paper_does_not_break_the_join_key(db_session):
    """(paper_id, author_id) is the primary key, so a duplicate would violate it."""
    upsert_records(db_session, [record(authors=["Ada Lovelace", "Ada Lovelace"])])
    db_session.commit()

    assert count(db_session, PaperAuthor) == 1


def test_a_revision_that_drops_an_author_removes_the_link(db_session):
    upsert_records(db_session, [record(authors=["Kept Author", "Dropped Author"])])
    db_session.commit()

    upsert_records(
        db_session,
        [record(authors=["Kept Author"], updated=UPDATED + timedelta(days=1))],
    )
    db_session.commit()

    assert count(db_session, PaperAuthor) == 1
    # The author row itself stays: they may be on other papers.
    assert count(db_session, Author) == 2


# --- categories -------------------------------------------------------------


def test_categories_are_shared_across_papers(db_session):
    upsert_records(
        db_session,
        [
            record("2401.00001", categories=["cs.LG", "cs.AI"], primary="cs.LG"),
            record("2401.00002", categories=["cs.LG", "stat.ML"], primary="cs.LG"),
        ],
    )
    db_session.commit()

    assert count(db_session, Category) == 3
    assert count(db_session, PaperCategory) == 4


def test_the_primary_category_is_flagged_exactly_once(db_session):
    upsert_records(db_session, [record(categories=["cs.LG", "cs.AI", "stat.ML"], primary="cs.AI")])
    db_session.commit()

    primaries = db_session.scalars(
        select(Category.code)
        .join(PaperCategory, PaperCategory.category_id == Category.id)
        .where(PaperCategory.is_primary.is_(True))
    ).all()

    assert primaries == ["cs.AI"]


def test_a_revision_that_gains_a_category_updates_the_links(db_session):
    upsert_records(db_session, [record(categories=["cs.LG"])])
    db_session.commit()

    upsert_records(
        db_session,
        [record(categories=["cs.LG", "cs.CL"], updated=UPDATED + timedelta(days=1))],
    )
    db_session.commit()

    assert count(db_session, PaperCategory) == 2


# --- partial and awkward data -----------------------------------------------


def test_missing_optional_fields_do_not_break_the_upsert(db_session):
    """The brief: re-fetching must not "crash on partial data"."""
    stats = upsert_records(db_session, [record(doi=None, journal_ref=None)])
    db_session.commit()

    assert stats.inserted == 1
    paper = db_session.scalar(select(Paper))
    assert paper.doi is None
    assert paper.journal_ref is None


def test_a_paper_with_no_authors_is_still_stored(db_session):
    stats = upsert_records(db_session, [record(authors=[])])
    db_session.commit()

    assert stats.inserted == 1
    assert count(db_session, Paper) == 1
    assert count(db_session, PaperAuthor) == 0


def test_duplicate_ids_within_one_batch_do_not_raise(db_session):
    """Overlapping pages can carry the same paper twice in a single run."""
    duplicated = record()
    later = replace(duplicated, title="The Later Copy")

    stats = upsert_records(db_session, [duplicated, later])
    db_session.commit()

    assert stats.skipped_duplicates == 1
    assert count(db_session, Paper) == 1
    assert db_session.scalar(select(Paper.title)) == "The Later Copy"


def test_an_empty_batch_is_a_no_op(db_session):
    stats = upsert_records(db_session, [])

    assert stats.seen == 0
    assert count(db_session, Paper) == 0


def test_old_style_arxiv_ids_round_trip(db_session):
    upsert_records(db_session, [record("cs.LG/0001001", version=2)])
    db_session.commit()

    assert db_session.scalar(select(Paper.arxiv_id)) == "cs.LG/0001001"


# --- scale and concurrency --------------------------------------------------


def test_a_run_larger_than_one_batch_is_written_completely(db_session, monkeypatch):
    """Statement size must not grow with the run.

    Postgres caps a statement at 65,535 bind parameters, so one INSERT for the
    whole run works at 1,200 papers and fails outright near 5,000. The limits are
    shrunk here so the batching is exercised without inserting thousands of rows.
    """
    monkeypatch.setattr(pipeline, "PAPERS_PER_BATCH", 3)
    monkeypatch.setattr(pipeline, "ROWS_PER_STATEMENT", 2)
    records = [
        record(f"2401.{n:05d}", authors=[f"Author {n}", "Shared Author"], categories=["cs.LG"])
        for n in range(10)
    ]

    stats = upsert_records(db_session, records)
    db_session.commit()

    assert stats.inserted == 10
    assert stats.authors_created == 11  # ten distinct, plus the shared one counted once
    assert stats.categories_created == 1
    assert count(db_session, Paper) == 10
    assert count(db_session, PaperAuthor) == 20
    assert count(db_session, PaperCategory) == 10


def test_batching_does_not_change_what_a_rerun_reports(db_session, monkeypatch):
    monkeypatch.setattr(pipeline, "PAPERS_PER_BATCH", 3)
    records = [record(f"2401.{n:05d}") for n in range(10)]
    upsert_records(db_session, records)
    db_session.commit()

    revised = replace(records[7], title="Revised", content_hash=content_hash("Revised", "x"))
    revised = replace(revised, updated_at=UPDATED + timedelta(days=1))
    stats = upsert_records(db_session, [*records[:7], revised, *records[8:]])

    assert (stats.inserted, stats.updated, stats.unchanged) == (0, 1, 9)
    assert stats.authors_created == 0


def test_a_second_ingest_waits_for_the_first_rather_than_colliding(db_session, database_url):
    """Overlapping runs would each rewrite the same link rows and collide on the
    join tables' primary keys. The advisory lock makes the second one queue."""
    upsert_records(db_session, [record()])  # holds the lock until this transaction ends

    other = create_engine(database_url)
    try:
        with other.connect() as connection:
            contended = connection.scalar(
                text("SELECT NOT pg_try_advisory_xact_lock(:key)"),
                {"key": pipeline._INGEST_LOCK_KEY},
            )
            connection.rollback()
            db_session.commit()
            released = connection.scalar(
                text("SELECT pg_try_advisory_xact_lock(:key)"),
                {"key": pipeline._INGEST_LOCK_KEY},
            )
    finally:
        other.dispose()

    assert contended is True
    assert released is True


def test_the_database_refuses_a_second_primary_category(db_session):
    """The invariant is the schema's, not just the ingest code's."""
    upsert_records(db_session, [record(categories=["cs.LG", "cs.AI"], primary="cs.LG")])
    db_session.flush()
    paper_id = db_session.scalar(select(Paper.id))
    other_category = db_session.scalar(select(Category.id).where(Category.code == "cs.AI"))

    with pytest.raises(IntegrityError, match="uq_paper_categories_one_primary"):
        db_session.execute(
            text(
                "UPDATE paper_categories SET is_primary = true "
                "WHERE paper_id = :paper AND category_id = :category"
            ),
            {"paper": paper_id, "category": other_category},
        )
    db_session.rollback()
