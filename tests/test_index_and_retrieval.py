"""Indexing and vector retrieval against a real Postgres with pgvector.

The model is faked — these are about the bookkeeping around it, which is where
the claims are: that reindexing touches only what changed, that progress
survives an interrupted run, and that retrieval never compares vectors from two
different models. The SQL, the vector column and the HNSW index are all real.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, update

from app.api.deps import get_answerer, session_dependency
from app.api.main import create_app
from app.arxiv.parser import PaperRecord, content_hash
from app.config import Settings, get_settings
from app.ingest.pipeline import upsert_records
from app.models import Paper, PaperEmbedding
from app.rag.answerer import Answerer
from app.rag.indexer import EmbeddingDimensionError, count_current, reindex, select_pending
from app.rag.retriever import retrieve

from .helpers import FakeEmbedder

pytestmark = pytest.mark.integration

WHEN = datetime(2024, 1, 15, 10, 0, tzinfo=UTC)


def paper(arxiv_id: str, topic: str) -> PaperRecord:
    title, abstract = f"A study of {topic}", f"Everything about {topic}."
    return PaperRecord(
        arxiv_id=arxiv_id,
        version=1,
        title=title,
        abstract=abstract,
        primary_category="cs.LG",
        categories=["cs.LG"],
        authors=["Ada Lovelace"],
        published_at=WHEN,
        updated_at=WHEN,
        doi=None,
        journal_ref=None,
        comment=None,
        pdf_url=None,
        content_hash=content_hash(title, abstract),
    )


CORPUS = [paper("2401.00001", "alpha"), paper("2401.00002", "beta"), paper("2401.00003", "gamma")]


@pytest.fixture
def corpus(db_session):
    upsert_records(db_session, CORPUS)
    db_session.commit()
    return db_session


def stored_embeddings(session) -> int:
    return session.scalar(select(func.count()).select_from(PaperEmbedding)) or 0


# --- incremental reindexing -------------------------------------------------


def test_the_first_run_embeds_every_paper(corpus):
    stats = reindex(corpus, embedder=FakeEmbedder())

    assert (stats.considered, stats.embedded) == (3, 3)
    assert count_current(corpus, "fake-v1") == 3


def test_a_second_run_has_nothing_to_do(corpus):
    reindex(corpus, embedder=FakeEmbedder())
    again = FakeEmbedder()

    stats = reindex(corpus, embedder=again)

    assert stats.considered == 0
    assert again.embedded == []


def test_only_the_paper_whose_text_changed_is_re_embedded(corpus):
    """The payoff of content hashing: one revision costs one embedding, not 1,200."""
    reindex(corpus, embedder=FakeEmbedder())
    revised = replace(
        CORPUS[1],
        abstract="Now about alpha instead.",
        content_hash=content_hash(CORPUS[1].title, "Now about alpha instead."),
        updated_at=datetime(2024, 3, 1, tzinfo=UTC),
    )
    upsert_records(corpus, [revised])
    corpus.commit()
    again = FakeEmbedder()

    stats = reindex(corpus, embedder=again)

    assert stats.embedded == 1
    assert "Now about alpha instead." in again.embedded[0]
    assert count_current(corpus, "fake-v1") == 3


def test_an_embedding_built_from_old_text_is_detected_and_replaced(corpus):
    """Covers the race where reindex reads a paper just before ingest revises it:
    the vector lands with the old hash, and the next run must notice."""
    reindex(corpus, embedder=FakeEmbedder())
    corpus.execute(
        update(Paper).where(Paper.arxiv_id == "2401.00001").values(content_hash="0" * 64)
    )
    corpus.commit()

    assert count_current(corpus, "fake-v1") == 2
    stats = reindex(corpus, embedder=FakeEmbedder())

    assert (stats.embedded, stats.removed_stale) == (1, 1)
    assert count_current(corpus, "fake-v1") == 3


def test_changing_the_model_re_embeds_everything(corpus):
    """No special case: rows from another model are simply not current."""
    reindex(corpus, embedder=FakeEmbedder("fake-v1"))

    assert count_current(corpus, "fake-v2") == 0
    stats = reindex(corpus, embedder=FakeEmbedder("fake-v2"))

    assert stats.embedded == 3
    assert count_current(corpus, "fake-v2") == 3
    assert stored_embeddings(corpus) == 3, "old vectors are replaced, not left alongside"


def test_rebuild_re_embeds_papers_that_are_already_current(corpus):
    reindex(corpus, embedder=FakeEmbedder())

    stats = reindex(corpus, embedder=FakeEmbedder(), rebuild=True)

    assert stats.embedded == 3
    assert stored_embeddings(corpus) == 3


def test_an_interrupted_run_keeps_the_batches_it_finished(corpus):
    """Embedding is the slow step, so finished work has to survive a crash."""
    dying = FakeEmbedder()
    dying.fail_after_batches = 2

    with pytest.raises(RuntimeError, match="died"):
        reindex(corpus, embedder=dying, batch_size=1)
    corpus.rollback()

    assert stored_embeddings(corpus) == 2
    assert len(select_pending(corpus, "fake-v1")) == 1

    resumed = reindex(corpus, embedder=FakeEmbedder(), batch_size=1)
    assert resumed.embedded == 1


def test_a_model_of_the_wrong_width_fails_with_the_cause(corpus):
    """Not with pgvector's "expected 384 dimensions", which names the symptom."""
    with pytest.raises(EmbeddingDimensionError, match="vector\\(384\\)"):
        reindex(corpus, embedder=FakeEmbedder("wide-model", dim=768))
    corpus.rollback()

    assert stored_embeddings(corpus) == 0


# --- retrieval --------------------------------------------------------------


def test_retrieval_returns_the_nearest_paper_first(corpus):
    embedder = FakeEmbedder()
    reindex(corpus, embedder=embedder)

    found = retrieve(corpus, embedder.embed_query("tell me about beta"), limit=3, model="fake-v1")

    assert found[0].arxiv_id == "2401.00002"
    assert len(found) == 3
    assert found[0].similarity > found[1].similarity
    assert found[0].rerank_score is None


def test_retrieval_honours_the_limit(corpus):
    embedder = FakeEmbedder()
    reindex(corpus, embedder=embedder)

    assert len(retrieve(corpus, embedder.embed_query("alpha"), limit=2, model="fake-v1")) == 2


def test_retrieval_ignores_vectors_from_another_model(corpus):
    """Mid-migration the table holds both. Comparing across them is meaningless,
    so a query sees only its own model's vectors — even if that is none yet."""
    old = FakeEmbedder("fake-v1")
    reindex(corpus, embedder=old)

    assert retrieve(corpus, old.embed_query("alpha"), limit=3, model="fake-v2") == []
    assert len(retrieve(corpus, old.embed_query("alpha"), limit=3, model="fake-v1")) == 3


# --- through the API --------------------------------------------------------


class TopScoreReranker:
    """Scores the first candidate as relevant and the rest as not."""

    def rerank(self, question, candidates, top_k):
        scores = [2.0] + [-9.0] * (len(candidates) - 1)
        return [
            replace(candidate, rerank_score=score)
            for candidate, score in zip(candidates, scores, strict=True)
        ][:top_k]


class EchoLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "Beta is covered [2401.00002]."


@pytest.fixture
def ask_client(corpus):
    """The real route, retriever and database, with the three models faked."""
    embedder = FakeEmbedder()
    reindex(corpus, embedder=embedder)
    llm = EchoLLM()

    @contextmanager
    def scope() -> Iterator:
        yield corpus

    answerer = Answerer(
        Settings(_env_file=None),
        embedder=embedder,
        reranker=TopScoreReranker(),
        llm=llm,
        session_factory=scope,
    )
    application = create_app()
    application.dependency_overrides[get_answerer] = lambda: answerer
    application.dependency_overrides[session_dependency] = lambda: corpus
    # Not the developer's `.env`: the health assertions below name the default model.
    application.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)
    with TestClient(application) as client:
        client.llm = llm  # type: ignore[attr-defined]
        yield client


def test_ask_answers_from_the_paper_retrieval_found(ask_client):
    body = ask_client.post("/ask", json={"question": "What is known about beta?"}).json()

    assert body["abstained"] is False
    assert [source["arxiv_id"] for source in body["sources"]] == ["2401.00002"]
    assert body["sources"][0]["url"] == "https://arxiv.org/abs/2401.00002"
    assert "arXiv:2401.00002" in ask_client.llm.prompts[0]
    assert "arXiv:2401.00001" not in ask_client.llm.prompts[0], "sub-threshold papers stay out"


def test_health_counts_only_embeddings_retrieval_can_use(ask_client, corpus):
    """Vectors from a previous model are not "embedded" in any useful sense."""
    assert ask_client.get("/health").json()["embedded"] == 0  # configured model has none yet

    corpus.execute(update(PaperEmbedding).values(model=Settings(_env_file=None).embedding_model))
    corpus.commit()
    body = ask_client.get("/health").json()

    assert (body["papers"], body["embedded"], body["awaiting_embedding"]) == (3, 3, 0)
