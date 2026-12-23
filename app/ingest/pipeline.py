"""Persist `PaperRecord`s idempotently.

Re-running ingestion must not duplicate rows, must pick up papers that changed
upstream, and must not crash on partial data. That is the whole job here.

**Shape of the thing:** read the current state of the incoming ids, classify each
record as new / changed / unchanged in Python, then write only what needs writing.
A single clever statement inferring inserted-vs-updated from `xmax` would be
faster, but at ~1,200 rows the read costs milliseconds and this version can be
checked by eye — which matters more.

**Writes are batched** so that no statement's size depends on the size of the
run, and a whole run is still one transaction: it lands completely or not at all.

**Change detection** compares two things, because they mean different things:

* `updated_at` moved → arXiv revised the paper; refresh the row.
* `content_hash` moved → the *text* changed, so any embedding built from the old
  text is stale. Delete that one embedding row and the reindex step re-embeds
  exactly this paper rather than the whole corpus.

A paper can have a new `updated_at` with an unchanged hash — a metadata-only
revision. Those must keep their embedding, or every metadata touch would trigger a
pointless re-embed.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, cast

from sqlalchemy import CursorResult, delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.arxiv.parser import PaperRecord, author_name_key
from app.models import (
    Author,
    Category,
    Paper,
    PaperAuthor,
    PaperCategory,
    PaperEmbedding,
)

logger = logging.getLogger(__name__)

# Bounds on statement size. Postgres' wire protocol caps a statement at 65,535
# bind parameters, and a multi-row INSERT spends one per column per row, so an
# unbatched write that is fine at 1,200 papers fails outright at around 5,000.
# Papers are processed this many at a time, and no single statement carries more
# than `ROWS_PER_STATEMENT` rows (the widest row, a paper, has 13 columns).
PAPERS_PER_BATCH = 500
ROWS_PER_STATEMENT = 1000

# Arbitrary, but fixed: the key every ingest run takes its advisory lock on.
_INGEST_LOCK_KEY = 0x6172786976  # "arxiv"


@dataclass
class IngestStats:
    """What a run actually did. Printed by the CLI and asserted by the tests."""

    seen: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    authors_created: int = 0
    categories_created: int = 0
    embeddings_invalidated: int = 0
    skipped_duplicates: int = 0

    def as_rows(self) -> list[tuple[str, int]]:
        return [
            ("papers seen", self.seen),
            ("inserted", self.inserted),
            ("updated", self.updated),
            ("unchanged", self.unchanged),
            ("duplicate ids in feed", self.skipped_duplicates),
            ("authors created", self.authors_created),
            ("categories created", self.categories_created),
            ("embeddings invalidated", self.embeddings_invalidated),
        ]


@dataclass
class _Existing:
    """The slice of a stored paper that change detection needs."""

    id: int
    content_hash: str
    updated_at: datetime


@dataclass
class _Classified:
    new: list[PaperRecord] = field(default_factory=list)
    changed: list[PaperRecord] = field(default_factory=list)
    unchanged: list[PaperRecord] = field(default_factory=list)
    # Papers whose text changed, so their embeddings are stale.
    text_changed_ids: list[str] = field(default_factory=list)


def upsert_records(session: Session, records: list[PaperRecord]) -> IngestStats:
    """Insert or update papers, authors, categories and their links.

    Safe to call repeatedly with the same records: the second run reports
    everything as unchanged and writes nothing.
    """
    stats = IngestStats(seen=len(records))
    if not records:
        return stats

    records, stats.skipped_duplicates = _deduplicate(records)

    # One writer at a time. Two overlapping runs (a cron firing while a manual
    # run is still going) would each delete and re-insert the same link rows and
    # collide on the join tables' primary keys. A transaction-scoped advisory
    # lock makes the second run wait for the first to commit, then see its rows.
    session.execute(select(func.pg_advisory_xact_lock(_INGEST_LOCK_KEY)))

    for batch in _chunks(records, PAPERS_PER_BATCH):
        _upsert_batch(session, batch, stats)

    if not stats.inserted and not stats.updated:
        logger.info("nothing to write: all %d papers already current", len(records))
    session.flush()
    return stats


def _upsert_batch(session: Session, records: Sequence[PaperRecord], stats: IngestStats) -> None:
    existing = _load_existing(session, [r.arxiv_id for r in records])
    classified = _classify(records, existing)

    stats.inserted += len(classified.new)
    stats.updated += len(classified.changed)
    stats.unchanged += len(classified.unchanged)

    to_write = classified.new + classified.changed
    if not to_write:
        return

    stats.authors_created += _upsert_authors(session, to_write)
    stats.categories_created += _upsert_categories(session, to_write)

    paper_ids = _upsert_papers(session, to_write)
    _replace_links(session, to_write, paper_ids)

    stats.embeddings_invalidated += _invalidate_embeddings(
        session, [paper_ids[a] for a in classified.text_changed_ids if a in paper_ids]
    )


def _chunks[T](items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for offset in range(0, len(items), size):
        yield items[offset : offset + size]


# --- classification ---------------------------------------------------------


def _deduplicate(records: list[PaperRecord]) -> tuple[list[PaperRecord], int]:
    """Keep one record per `arxiv_id`, last wins.

    A single feed can carry the same paper twice when pages overlap — arXiv's
    `start` is not a stable cursor while papers are being revised underneath it.
    Passing duplicates into one `INSERT … ON CONFLICT` raises
    `CardinalityViolation`, so they are collapsed before they get there.
    """
    by_id: dict[str, PaperRecord] = {}
    for record in records:
        by_id[record.arxiv_id] = record
    return list(by_id.values()), len(records) - len(by_id)


def _load_existing(session: Session, arxiv_ids: list[str]) -> dict[str, _Existing]:
    rows = session.execute(
        select(Paper.id, Paper.arxiv_id, Paper.content_hash, Paper.updated_at).where(
            Paper.arxiv_id.in_(arxiv_ids)
        )
    ).all()
    return {
        arxiv_id: _Existing(id=row_id, content_hash=content_hash, updated_at=updated_at)
        for row_id, arxiv_id, content_hash, updated_at in rows
    }


def _classify(records: Sequence[PaperRecord], existing: dict[str, _Existing]) -> _Classified:
    result = _Classified()
    for record in records:
        current = existing.get(record.arxiv_id)
        if current is None:
            result.new.append(record)
            continue

        text_changed = current.content_hash != record.content_hash
        # Compare as UTC: a driver returning naive datetimes would otherwise
        # make every comparison raise or silently mis-order.
        stored_updated = _as_utc(current.updated_at)
        metadata_changed = stored_updated != _as_utc(record.updated_at)

        if text_changed or metadata_changed:
            result.changed.append(record)
            if text_changed:
                result.text_changed_ids.append(record.arxiv_id)
        else:
            result.unchanged.append(record)
    return result


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


# --- writes -----------------------------------------------------------------


def _upsert_authors(session: Session, records: Sequence[PaperRecord]) -> int:
    """Insert unseen authors, keyed on the normalised `name_key`. Returns how many were new."""
    by_key: dict[str, str] = {}
    for record in records:
        for name in record.authors:
            by_key.setdefault(author_name_key(name), name)

    rows = [{"name_key": key, "full_name": name} for key, name in by_key.items()]
    created = 0
    for chunk in _chunks(rows, ROWS_PER_STATEMENT):
        # RETURNING yields only the rows this statement actually inserted, so
        # the count is exact without a separate "which already exist" query.
        statement = (
            insert(Author)
            .values(chunk)
            .on_conflict_do_nothing(index_elements=["name_key"])
            .returning(Author.id)
        )
        created += len(session.execute(statement).all())
    return created


def _upsert_categories(session: Session, records: Sequence[PaperRecord]) -> int:
    codes = sorted({code for record in records for code in record.categories})
    created = 0
    for chunk in _chunks(codes, ROWS_PER_STATEMENT):
        statement = (
            insert(Category)
            .values([{"code": code} for code in chunk])
            .on_conflict_do_nothing(index_elements=["code"])
            .returning(Category.id)
        )
        created += len(session.execute(statement).all())
    return created


_PAPER_COLUMNS_REFRESHED_ON_CONFLICT = (
    # `first_seen_at` is deliberately absent: it records when *we* first saw the
    # paper and must survive every later revision.
    "version",
    "title",
    "abstract",
    "primary_category",
    "published_at",
    "updated_at",
    "doi",
    "journal_ref",
    "comment",
    "pdf_url",
    "content_hash",
    "last_ingested_at",
)


def _upsert_papers(session: Session, records: Sequence[PaperRecord]) -> dict[str, int]:
    """Upsert papers on `arxiv_id`; returns arxiv_id -> primary key."""
    now = datetime.now(UTC)
    payload = [
        {
            "arxiv_id": r.arxiv_id,
            "version": r.version,
            "title": r.title,
            "abstract": r.abstract,
            "primary_category": r.primary_category,
            "published_at": r.published_at,
            "updated_at": r.updated_at,
            "doi": r.doi,
            "journal_ref": r.journal_ref,
            "comment": r.comment,
            "pdf_url": r.pdf_url,
            "content_hash": r.content_hash,
            "last_ingested_at": now,
        }
        for r in records
    ]

    paper_ids: dict[str, int] = {}
    for chunk in _chunks(payload, ROWS_PER_STATEMENT):
        base = insert(Paper).values(chunk)
        statement = base.on_conflict_do_update(
            index_elements=["arxiv_id"],
            set_={column: base.excluded[column] for column in _PAPER_COLUMNS_REFRESHED_ON_CONFLICT},
        ).returning(Paper.id, Paper.arxiv_id)
        for paper_id, arxiv_id in session.execute(statement).all():
            paper_ids[arxiv_id] = paper_id
    return paper_ids


def _replace_links(
    session: Session, records: Sequence[PaperRecord], paper_ids: dict[str, int]
) -> None:
    """Rewrite author and category links for the papers we just wrote.

    Delete-then-insert rather than diffing: a revision can drop an author or a
    category as easily as add one, and at this size the diff is not worth the
    extra branches.
    """
    ids = [paper_ids[r.arxiv_id] for r in records if r.arxiv_id in paper_ids]
    if not ids:
        return

    session.execute(delete(PaperAuthor).where(PaperAuthor.paper_id.in_(ids)))
    session.execute(delete(PaperCategory).where(PaperCategory.paper_id.in_(ids)))

    author_ids = _lookup_author_ids(session, records)
    category_ids = _lookup_category_ids(session, records)

    author_rows = []
    category_rows = []
    for record in records:
        paper_id = paper_ids.get(record.arxiv_id)
        if paper_id is None:
            continue

        seen_authors: set[int] = set()
        for position, name in enumerate(record.authors):
            author_id = author_ids.get(author_name_key(name))
            # The join table's primary key is (paper_id, author_id), so a paper
            # listing the same person twice would violate it.
            if author_id is None or author_id in seen_authors:
                continue
            seen_authors.add(author_id)
            author_rows.append({"paper_id": paper_id, "author_id": author_id, "position": position})

        for code in record.categories:
            category_id = category_ids.get(code)
            if category_id is None:
                continue
            category_rows.append(
                {
                    "paper_id": paper_id,
                    "category_id": category_id,
                    "is_primary": code == record.primary_category,
                }
            )

    for author_chunk in _chunks(author_rows, ROWS_PER_STATEMENT):
        session.execute(insert(PaperAuthor).values(author_chunk))
    for category_chunk in _chunks(category_rows, ROWS_PER_STATEMENT):
        session.execute(insert(PaperCategory).values(category_chunk))


def _lookup_author_ids(session: Session, records: Sequence[PaperRecord]) -> dict[str, int]:
    keys = sorted({author_name_key(name) for record in records for name in record.authors})
    found: dict[str, int] = {}
    for chunk in _chunks(keys, ROWS_PER_STATEMENT):
        rows = session.execute(
            select(Author.name_key, Author.id).where(Author.name_key.in_(chunk))
        ).all()
        found.update((name_key, author_id) for name_key, author_id in rows)
    return found


def _lookup_category_ids(session: Session, records: Sequence[PaperRecord]) -> dict[str, int]:
    codes = sorted({code for record in records for code in record.categories})
    found: dict[str, int] = {}
    for chunk in _chunks(codes, ROWS_PER_STATEMENT):
        rows = session.execute(
            select(Category.code, Category.id).where(Category.code.in_(chunk))
        ).all()
        found.update((code, category_id) for code, category_id in rows)
    return found


def _invalidate_embeddings(session: Session, paper_ids: list[int]) -> int:
    """Drop embeddings whose source text has changed.

    This is what makes re-indexing incremental: only papers whose abstract or
    title actually moved get re-embedded, not all 1,200.
    """
    if not paper_ids:
        return 0
    result = session.execute(delete(PaperEmbedding).where(PaperEmbedding.paper_id.in_(paper_ids)))
    return cast(CursorResult[Any], result).rowcount or 0
