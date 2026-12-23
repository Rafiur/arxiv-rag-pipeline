"""Cross-encoder reranking.

Stage two of three. A bi-encoder compares two independently-computed vectors and
never sees question and document together; a cross-encoder does, which is what
makes it discriminating on a corpus where every document is an ML paper and
everything looks superficially similar. So: retrieve 20 for recall, rerank to 5
for precision, and spend the model budget on the stage whose output reaches the
user.

**The import path is not the documented one.** `TextCrossEncoder` lives at
`fastembed.rerank.cross_encoder`, not the package root.

Scores are raw relevance logits, not probabilities, and they are only comparable
within one model. Where "relevant" starts is therefore measured rather than
assumed: `sigmoid(0) = 0.5` suggests zero, and calibration on this corpus put it
near -3. See `scripts/calibrate.py`.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING

from app.config import Settings, get_settings
from app.rag.retriever import Candidate

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

logger = logging.getLogger(__name__)

# `lru_cache` deduplicates results, not concurrent first calls: two requests
# arriving together would each load the model. The lock makes loading happen once.
_load_lock = threading.Lock()


@lru_cache(maxsize=4)
def _load_cached(model_name: str) -> TextCrossEncoder:
    # Imported here, not at module scope: fastembed pulls in onnxruntime, and
    # nothing should pay for that until a model is actually needed.
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    logger.info("loading reranker %s (first call only)", model_name)
    model = TextCrossEncoder(model_name)
    logger.info("reranker ready")
    return model


def _load_model(model_name: str) -> TextCrossEncoder:
    with _load_lock:
        return _load_cached(model_name)


class Reranker:
    """Scores `(question, passage)` pairs and orders by relevance."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model_name = self._settings.rerank_model

    @property
    def model_name(self) -> str:
        return self._model_name

    def load(self) -> None:
        """Load the model now rather than on first use."""
        _load_model(self._model_name)

    def rerank(self, question: str, candidates: Sequence[Candidate], top_k: int) -> list[Candidate]:
        """Return the `top_k` most relevant candidates, each carrying its score.

        Ordering comes from the cross-encoder alone; the vector similarity that
        produced the candidate set is kept on the object for transparency but no
        longer influences the order. The input candidates are left untouched —
        scored copies are returned.
        """
        if not candidates:
            return []

        passages = [candidate.as_passage() for candidate in candidates]
        scores = [
            float(score) for score in _load_model(self._model_name).rerank(question, passages)
        ]

        ordered = sorted(
            zip(scores, candidates, strict=True), key=lambda pair: pair[0], reverse=True
        )
        logger.info("reranked %d candidate(s); best score %.4f", len(ordered), ordered[0][0])
        return [
            replace(candidate, rerank_score=round(score, 4)) for score, candidate in ordered[:top_k]
        ]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()
