"""Embed papers that need it, and only those.

A paper needs embedding when it has no `paper_embeddings` row, when the row's
`source_hash` no longer matches the paper's `content_hash`, or when the row was
produced by a different model. Re-running after a revision re-encodes exactly the
papers whose text moved, not the whole corpus, and switching models re-embeds
everything without any special-case code.

**Each batch is committed as it completes.** Embedding is the slow part of the
system, so progress is made durable as it goes: a run interrupted at batch 90 of
100 resumes at batch 91, because the first 90 are already current and the
selection rule skips them.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from sqlalchemy import ColumnElement, CursorResult, and_, delete, func, not_, select
from sqlalchemy.orm import Session

from app.models import EMBEDDING_DIM, Category, Paper, PaperCategory, PaperEmbedding
from app.rag.embedder import Embedder, build_embedding_text, get_embedder

logger = logging.getLogger(__name__)


class EmbeddingDimensionError(RuntimeError):
    """The configured model's output does not fit the vector column."""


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


def _is_current(model_name: str) -> ColumnElement[bool]:
    """True for an embedding row that matches its paper's text and the model in use.

    The one definition of "current", shared by the selection of what to embed and
    by every count reported to an operator, so the two cannot disagree.
    """
    return and_(
        PaperEmbedding.source_hash == Paper.content_hash,
        PaperEmbedding.model == model_name,
    )


def count_current(session: Session, model_name: str) -> int:
    """How many papers have an embedding that retrieval can actually use."""
    return (
        session.scalar(
            select(func.count())
            .select_from(PaperEmbedding)
            .join(Paper, Paper.id == PaperEmbedding.paper_id)
            .where(_is_current(model_name))
        )
        or 0
    )


def select_pending(session: Session, model_name: str, *, rebuild: bool = False) -> list[int]:
    """Ids of papers whose embedding is missing, stale, or from another model."""
    if rebuild:
        return list(session.scalars(select(Paper.id).order_by(Paper.id)).all())

    query = (
        select(Paper.id)
        .outerjoin(PaperEmbedding, PaperEmbedding.paper_id == Paper.id)
        .where(PaperEmbedding.paper_id.is_(None) | not_(_is_current(model_name)))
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
    """Embed every paper that needs it, committing after each batch."""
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
        _check_dimension(vectors, embedder.model_name)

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
        # Delete and insert land together, so a reader never sees a paper
        # without its vector, and the batch survives a later failure.
        session.commit()
        stats.embedded += len(rows)
        logger.info("embedded %d/%d", stats.embedded, stats.considered)

    if stats.truncated:
        logger.warning(
            "%d of %d documents hit the 512-token limit and lost their tail",
            stats.truncated,
            stats.embedded,
        )
    return stats


def _check_dimension(vectors: Sequence[Sequence[float]], model_name: str) -> None:
    """Fail with the cause, not with pgvector's complaint about the symptom."""
    if vectors and len(vectors[0]) != EMBEDDING_DIM:
        raise EmbeddingDimensionError(
            f"{model_name} produces {len(vectors[0])}-dimensional vectors but the "
            f"paper_embeddings column is vector({EMBEDDING_DIM}). Changing the width "
            f"needs a migration and a full re-embed; see app/models.py."
        )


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
    result = session.execute(delete(PaperEmbedding).where(PaperEmbedding.paper_id.in_(paper_ids)))
    return cast(CursorResult[Any], result).rowcount or 0
