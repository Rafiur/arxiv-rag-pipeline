"""Embed papers that need it, and only those.

The selection rule is the payoff from session 3's change detection: a paper needs
embedding when it has no `paper_embeddings` row, or when the row's `source_hash`
no longer matches the paper's `content_hash`. Re-running after a revision
re-encodes exactly the papers whose text moved, not the whole corpus.

A model change is handled the same way: rows recorded under a different `model`
are stale by definition, so switching models re-embeds everything without any
special-case code.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from app.models import Category, Paper, PaperCategory, PaperEmbedding
from app.rag.embedder import Embedder, build_embedding_text, get_embedder

logger = logging.getLogger(__name__)


@dataclass
class IndexStats:
    considered: int = 0
    embedded: int = 0
    truncated: int = 0
    removed_stale: int = 0

    def as_rows(self) -> list[tuple[str, int]]:
        return [
            ("papers needing embedding", self.considered),
            ("embedded", self.embedded),
            ("stale rows removed", self.removed_stale),
            ("truncated at 512 tokens", self.truncated),
        ]


def select_pending(session: Session, model_name: str, *, rebuild: bool = False) -> list[int]:
    """Ids of papers whose embedding is missing, stale, or from another model."""
    if rebuild:
        return list(session.scalars(select(Paper.id).order_by(Paper.id)).all())

    query = (
        select(Paper.id)
        .outerjoin(PaperEmbedding, PaperEmbedding.paper_id == Paper.id)
        .where(
            or_(
                PaperEmbedding.paper_id.is_(None),
                PaperEmbedding.source_hash != Paper.content_hash,
                PaperEmbedding.model != model_name,
            )
        )
        .order_by(Paper.id)
    )
    return list(session.scalars(query).all())


def reindex(
    session: Session,
    *,
    embedder: Embedder | None = None,
    batch_size: int = 64,
    rebuild: bool = False,
) -> IndexStats:
    """Embed every paper that needs it, in batches."""
    embedder = embedder or get_embedder()
    stats = IndexStats()

    pending = select_pending(session, embedder.model_name, rebuild=rebuild)
    stats.considered = len(pending)
    if not pending:
        logger.info("every paper already has a current embedding")
        return stats

    logger.info("embedding %d paper(s) with %s", len(pending), embedder.model_name)

    for offset in range(0, len(pending), batch_size):
        batch_ids = pending[offset : offset + batch_size]
        rows = _load_batch(session, batch_ids)
        if not rows:
            continue

        texts = [build_embedding_text(r.title, r.abstract, r.categories) for r in rows]
        report = embedder.count_truncated(texts)
        stats.truncated += report.truncated

        vectors = embedder.embed_documents(texts)

        # Replace rather than update: a paper may have no row at all, and delete
        # plus insert is one code path instead of two.
        stats.removed_stale += _delete_existing(session, [r.id for r in rows])
        session.add_all(
            PaperEmbedding(
                paper_id=row.id,
                embedding=vector,
                model=embedder.model_name,
                source_hash=row.content_hash,
            )
            for row, vector in zip(rows, vectors, strict=True)
        )
        session.flush()
        stats.embedded += len(rows)
        logger.info("embedded %d/%d", stats.embedded, stats.considered)

    if stats.truncated:
        logger.warning(
            "%d of %d documents hit the 512-token limit and lost their tail",
            stats.truncated,
            stats.embedded,
        )
    return stats


@dataclass
class _PaperRow:
    id: int
    title: str
    abstract: str
    content_hash: str
    categories: list[str]


def _load_batch(session: Session, paper_ids: Sequence[int]) -> list[_PaperRow]:
    """Papers plus their category codes, in one round trip each."""
    papers = session.execute(
        select(Paper.id, Paper.title, Paper.abstract, Paper.content_hash)
        .where(Paper.id.in_(paper_ids))
        .order_by(Paper.id)
    ).all()

    category_rows = session.execute(
        select(PaperCategory.paper_id, Category.code)
        .join(Category, Category.id == PaperCategory.category_id)
        .where(PaperCategory.paper_id.in_(paper_ids))
        # Primary first, so the anchoring prefix leads with the paper's own field.
        .order_by(PaperCategory.paper_id, PaperCategory.is_primary.desc(), Category.code)
    ).all()

    by_paper: dict[int, list[str]] = {}
    for paper_id, code in category_rows:
        by_paper.setdefault(paper_id, []).append(code)

    return [
        _PaperRow(
            id=row.id,
            title=row.title,
            abstract=row.abstract,
            content_hash=row.content_hash,
            categories=by_paper.get(row.id, []),
        )
        for row in papers
    ]


def _delete_existing(session: Session, paper_ids: Sequence[int]) -> int:
    result = session.execute(
        delete(PaperEmbedding).where(PaperEmbedding.paper_id.in_(paper_ids))
    )
    return result.rowcount or 0
