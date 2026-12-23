"""Shared test helpers.

Kept out of `conftest.py` because these are plain functions and classes rather
than fixtures, and out of the test modules so neither has to import the other.
"""

from __future__ import annotations

from app.models import EMBEDDING_DIM
from app.rag.embedder import TruncationReport

ATOM_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
  <opensearch:totalResults>{total}</opensearch:totalResults>
  <opensearch:startIndex>{start}</opensearch:startIndex>
  {entries}
</feed>
"""

ENTRY = "<entry><id>http://arxiv.org/abs/2401.{n:05d}v1</id><title>Paper {n}</title></entry>"


def feed(*, entries: int, total: int = 100, start: int = 0) -> str:
    """A minimal but correctly-namespaced Atom feed with `entries` entries."""
    body = "\n".join(ENTRY.format(n=start + i) for i in range(entries))
    return ATOM_TEMPLATE.format(total=total, start=start, entries=body)


class FakeClock:
    """A monotonic clock that only advances when something sleeps on it.

    Lets throttle and backoff be asserted exactly, without the suite waiting out
    a real 30-second retry.
    """

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


TOPICS = ("alpha", "beta", "gamma")


class FakeEmbedder:
    """Maps text onto one axis per topic word, so nearness is predictable.

    A text mentioning "alpha" points along axis 0, "beta" along axis 1, and so
    on. The small constant keeps every vector non-zero, since cosine distance
    is undefined for a zero vector.
    """

    def __init__(self, model_name: str = "fake-v1", *, dim: int = EMBEDDING_DIM) -> None:
        self.model_name = model_name
        self.dim = dim
        self.embedded: list[str] = []
        self.fail_after_batches: int | None = None
        self._batches = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.01] * self.dim
        for axis, topic in enumerate(TOPICS):
            vector[axis] += text.lower().count(topic)
        return vector

    def embed_documents(self, texts):
        if self.fail_after_batches is not None and self._batches >= self.fail_after_batches:
            raise RuntimeError("the embedding process died")
        self._batches += 1
        self.embedded.extend(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def count_truncated(self, texts) -> TruncationReport:
        return TruncationReport(documents=len(list(texts)))
