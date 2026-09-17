"""Cross-encoder reranking.

Stage two of three. A bi-encoder compares two independently-computed vectors and
never sees question and document together; a cross-encoder does, which is what
makes it discriminating on a corpus where every document is an ML paper and
everything looks superficially similar. So: retrieve 20 for recall, rerank to 5
for precision, and spend the model budget on the stage whose output reaches the
user.

**The import path is not the documented one.** On fastembed 0.8.0 `TextCrossEncoder`
is at `fastembed.rerank.cross_encoder`, not the package root.

Scores are raw relevance logits, not probabilities: zero is the natural decision
boundary (`sigmoid(0) = 0.5`, "as likely relevant as not"), which is what makes
the abstain threshold in `answerer.py` defensible rather than a tuned magic number.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.config import Settings, get_settings
from app.rag.retriever import Candidate

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _load_model(model_name: str) -> TextCrossEncoder:
    logger.info("loading reranker %s (first call only)", model_name)
    model = TextCrossEncoder(model_name)
    logger.info("reranker ready")
    return model


class Reranker:
    """Scores `(question, passage)` pairs and orders by relevance."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model_name = self._settings.rerank_model

    @property
    def model_name(self) -> str:
        return self._model_name

    def rerank(self, question: str, candidates: Sequence[Candidate], top_k: int) -> list[Candidate]:
        """Return the `top_k` most relevant candidates, each carrying its score.

        Ordering comes from the cross-encoder alone; the vector similarity that
        produced the candidate set is kept on the object for transparency but no
        longer influences the order.
        """
        if not candidates:
            return []

        passages = [candidate.as_passage() for candidate in candidates]
        scores = list(_load_model(self._model_name).rerank(question, passages))

        for candidate, score in zip(candidates, scores, strict=True):
            candidate.rerank_score = round(float(score), 4)

        ordered = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
        logger.info(
            "reranked %d candidate(s); best score %.4f",
            len(ordered),
            ordered[0].rerank_score or 0.0,
        )
        return ordered[:top_k]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()
