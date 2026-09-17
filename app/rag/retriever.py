"""Vector search over `paper_embeddings`.

Stage one of three. This optimises **recall, not precision**: it only has to get
the right paper somewhere into a candidate set of `RAG_CANDIDATE_K` (20) out of
~1,200, which is why a 33M-parameter encoder is enough here. The cross-encoder in
`reranker.py` does the ordering afterwards, reading question and document
together.

Distance is pgvector's cosine operator `<=>`, so `similarity = 1 - distance`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Paper, PaperEmbedding

logger = logging.getLogger(__name__)


@dataclass
class Candidate:
    """A retrieved paper, before reranking."""

    paper_id: int
    arxiv_id: str
    title: str
    abstract: str
    pdf_url: str | None
    similarity: float
    rerank_score: float | None = None

    @property
    def url(self) -> str:
        """Prefer the abstract page: it is what a human wants to open."""
        return f"https://arxiv.org/abs/{self.arxiv_id}"

    def as_passage(self) -> str:
        """What the cross-encoder scores and the prompt shows."""
        return f"{self.title}\n\n{self.abstract}"


def retrieve(session: Session, query_vector: list[float], limit: int) -> list[Candidate]:
    """The `limit` nearest papers by cosine distance."""
    distance = PaperEmbedding.embedding.cosine_distance(query_vector).label("distance")

    rows = session.execute(
        select(
            Paper.id,
            Paper.arxiv_id,
            Paper.title,
            Paper.abstract,
            Paper.pdf_url,
            distance,
        )
        .join(PaperEmbedding, PaperEmbedding.paper_id == Paper.id)
        .order_by(distance)
        .limit(limit)
    ).all()

    candidates = [
        Candidate(
            paper_id=row.id,
            arxiv_id=row.arxiv_id,
            title=row.title,
            abstract=row.abstract,
            pdf_url=row.pdf_url,
            similarity=round(1.0 - float(row.distance), 4),
        )
        for row in rows
    ]
    logger.info("retrieved %d candidate(s)", len(candidates))
    return candidates
