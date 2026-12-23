"""fastembed wrapper.

Two things here are easy to get wrong and expensive when you do:

**The model is a lazy singleton.** Loading `bge-small-en-v1.5` takes about nine
seconds. Doing that at import would make every CLI command and every test pay for
it; doing it per request would make `/ask` unusable. It loads once, on first use.

**Queries need an explicit prefix, and fastembed does not add it.** bge models
are asymmetric: a question should be encoded with "Represent this sentence for
searching relevant passages:" in front of it, while passages are encoded bare.
fastembed documents `query_embed()` as doing this — but measured with
bge-small-en-v1.5 on **fastembed 0.8.0 and again on 0.10.0, `query_embed()` and
`embed()` return byte-identical vectors for the same input**, so it does nothing
here. The prefix is therefore applied explicitly below. Relying on
`query_embed()` would have quietly cost retrieval quality with nothing in the
logs to show for it.

**What gets embedded** is `[categories] title\n\nabstract`. Prepending the
category codes costs nothing and gives the encoder topical anchoring; what you
embed matters more here than what you embed it with.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from app.config import Settings, get_settings

if TYPE_CHECKING:
    from fastembed import TextEmbedding

logger = logging.getLogger(__name__)

# bge-small truncates here. Documents longer than this lose their tail silently,
# which is worth counting rather than discovering later.
MAX_SEQUENCE_TOKENS = 512

# What bge expects in front of a search query. fastembed does not apply it
# (`query_embed` is identity for this model), so we do.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# `lru_cache` deduplicates results, not concurrent first calls: two requests
# arriving together would each load the model. The lock makes loading happen once.
_load_lock = threading.Lock()


@lru_cache(maxsize=4)
def _load_cached(model_name: str) -> TextEmbedding:
    # Imported here, not at module scope: fastembed pulls in onnxruntime, and
    # nothing should pay for that until a model is actually needed.
    from fastembed import TextEmbedding

    logger.info("loading embedding model %s (first call only)", model_name)
    model = TextEmbedding(model_name)
    logger.info("embedding model ready")
    return model


def _load_model(model_name: str) -> TextEmbedding:
    with _load_lock:
        return _load_cached(model_name)


def build_embedding_text(title: str, abstract: str, categories: Sequence[str]) -> str:
    """The exact string that goes into the encoder."""
    prefix = f"[{', '.join(categories)}] " if categories else ""
    return f"{prefix}{title}\n\n{abstract}"


@dataclass
class TruncationReport:
    """How much text the 512-token limit is costing us."""

    documents: int = 0
    truncated: int = 0
    exact: bool = True

    @property
    def percentage(self) -> float:
        return 100.0 * self.truncated / self.documents if self.documents else 0.0

    def describe(self) -> str:
        basis = "tokenizer" if self.exact else "word-count estimate"
        return (
            f"{self.truncated}/{self.documents} documents ({self.percentage:.1f}%) "
            f"exceed {MAX_SEQUENCE_TOKENS} tokens and are truncated [{basis}]"
        )


class Embedder:
    """Encodes documents and queries with the configured model."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model_name = self._settings.embedding_model

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def _model(self) -> TextEmbedding:
        return _load_model(self._model_name)

    def load(self) -> None:
        """Load the model now rather than on first use."""
        _load_model(self._model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode passages for storage."""
        return [vector.tolist() for vector in self._model.embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        """Encode a question, with the asymmetric prefix applied explicitly.

        Not `query_embed()`: that is identical to `embed()` for this model, so
        it would leave the prefix off. See the module docstring.
        """
        prefixed = f"{BGE_QUERY_PREFIX}{text}" if self._uses_bge_prefix else text
        vector: list[float] = next(iter(self._model.embed([prefixed]))).tolist()
        return vector

    @property
    def _uses_bge_prefix(self) -> bool:
        """Only bge models were trained with this instruction."""
        return "bge" in self._model_name.lower()

    # -- truncation accounting ---------------------------------------------

    def count_truncated(self, texts: Iterable[str]) -> TruncationReport:
        """How many documents exceed the model's sequence limit.

        Uses the real tokenizer when fastembed exposes one, and says so when it
        falls back to estimating — a number whose basis is unstated is worse than
        no number.
        """
        report = TruncationReport()
        tokenizer = self._tokenizer()
        report.exact = tokenizer is not None

        for text in texts:
            report.documents += 1
            if tokenizer is not None:
                # The tokenizer truncates internally at 512, so the length can
                # never *exceed* the cap — reaching it is the truncation signal.
                truncated = len(tokenizer.encode(text).ids) >= MAX_SEQUENCE_TOKENS
            else:
                # Rough English heuristic: ~0.75 words per token.
                truncated = int(len(text.split()) / 0.75) > MAX_SEQUENCE_TOKENS
            if truncated:
                report.truncated += 1
        return report

    def _tokenizer(self) -> Any | None:
        """fastembed does not promise this attribute; treat it as best-effort."""
        tokenizer = getattr(self._model.model, "tokenizer", None)
        if tokenizer is None:
            logger.debug("tokenizer not reachable on this fastembed build; estimating instead")
        return tokenizer


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
