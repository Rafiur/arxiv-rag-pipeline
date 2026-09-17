"""Persist `PaperRecord`s idempotently.

Re-running ingestion must not duplicate rows, must pick up papers that changed
upstream, and must not crash on partial data. That is the whole job here.

**Shape of the thing:** read the current state of the incoming ids, classify each
record as new / changed / unchanged in Python, then write only what needs writing.
A single clever statement inferring inserted-vs-updated from `xmax` would be
faster, but at ~1,200 rows the read costs milliseconds and this version can be
checked by eye — which matters more.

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
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import delete, select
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

    existing = _load_existing(session, [r.arxiv_id for r in records])
    classified = _classify(records, existing)

    stats.inserted = len(classified.new)
    stats.updated = len(classified.changed)
    stats.unchanged = len(classified.unchanged)

    to_write = classified.new + classified.changed
    if not to_write:
        logger.info("nothing to write: all %d papers already current", len(records))
        return stats

    stats.authors_created = _upsert_authors(session, to_write)
    stats.categories_created = _upsert_categories(session, to_write)

    paper_ids = _upsert_papers(session, to_write)
    _replace_links(session, to_write, paper_ids)

    stats.embeddings_invalidated = _invalidate_embeddings(
        session, [paper_ids[a] for a in classified.text_changed_ids if a in paper_ids]
    )

    session.flush()
    return stats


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


def _classify(records: list[PaperRecord], existing: dict[str, _Existing]) -> _Classified:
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


def _upsert_authors(session: Session, records: list[PaperRecord]) -> int:
    """Insert unseen authors, keyed on the normalised `name_key`."""
    by_key: dict[str, str] = {}
    for record in records:
        for name in record.authors:
            by_key.setdefault(author_name_key(name), name)
    if not by_key:
        return 0

    existing_keys = set(
        session.scalars(select(Author.name_key).where(Author.name_key.in_(by_key))).all()
    )

    session.execute(
        insert(Author)
        .values([{"name_key": key, "full_name": name} for key, name in by_key.items()])
        .on_conflict_do_nothing(index_elements=["name_key"])
    )
    return len(by_key) - len(existing_keys)


def _upsert_categories(session: Session, records: list[PaperRecord]) -> int:
    codes = {code for record in records for code in record.categories}
    if not codes:
        return 0

    existing = set(session.scalars(select(Category.code).where(Category.code.in_(codes))).all())

    session.execute(
        insert(Category)
        .values([{"code": code} for code in codes])
        .on_conflict_do_nothing(index_elements=["code"])
    )
    return len(codes) - len(existing)


def _upsert_papers(session: Session, records: list[PaperRecord]) -> dict[str, int]:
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

    statement = insert(Paper).values(payload)
    statement = statement.on_conflict_do_update(
        index_elements=["arxiv_id"],
        set_={
            # `first_seen_at` is deliberately absent: it records when *we* first
            # saw the paper and must survive every later revision.
            column: statement.excluded[column]
            for column in (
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
        },
    ).returning(Paper.id, Paper.arxiv_id)

    return {arxiv_id: paper_id for paper_id, arxiv_id in session.execute(statement).all()}


def _replace_links(
    session: Session, records: list[PaperRecord], paper_ids: dict[str, int]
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
            author_rows.append(
                {"paper_id": paper_id, "author_id": author_id, "position": position}
            )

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

    if author_rows:
        session.execute(insert(PaperAuthor).values(author_rows))
    if category_rows:
        session.execute(insert(PaperCategory).values(category_rows))


def _lookup_author_ids(session: Session, records: list[PaperRecord]) -> dict[str, int]:
    keys = {author_name_key(name) for record in records for name in record.authors}
    if not keys:
        return {}
    rows = session.execute(
        select(Author.name_key, Author.id).where(Author.name_key.in_(keys))
    ).all()
    return dict(rows)


def _lookup_category_ids(session: Session, records: list[PaperRecord]) -> dict[str, int]:
    codes = {code for record in records for code in record.categories}
    if not codes:
        return {}
    rows = session.execute(select(Category.code, Category.id).where(Category.code.in_(codes))).all()
    return dict(rows)


def _invalidate_embeddings(session: Session, paper_ids: list[int]) -> int:
    """Drop embeddings whose source text has changed.

    This is what makes re-indexing incremental: only papers whose abstract or
    title actually moved get re-embedded, not all 1,200.
    """
    if not paper_ids:
        return 0
    result = session.execute(
        delete(PaperEmbedding).where(PaperEmbedding.paper_id.in_(paper_ids))
    )
    return result.rowcount or 0
