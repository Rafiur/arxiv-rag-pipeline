"""`POST /ask` endpoint tests.

The pipeline itself is covered in `test_rag.py`; this is about the HTTP surface —
validation, status codes, response shape, and the operational failures a first
user is most likely to hit (no API key, an exhausted quota, a slow provider).

The `Answerer` is replaced through FastAPI's dependency overrides, so these tests
need neither a key nor a model download.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_answerer
from app.api.main import create_app
from app.rag.answerer import (
    ABSTAIN_MESSAGE,
    Answer,
    AnswererError,
    LLMRateLimited,
    LLMTimeout,
    MissingApiKey,
)
from app.rag.retriever import Candidate


def candidate(arxiv_id: str = "2401.00001", *, score: float = 4.2) -> Candidate:
    return Candidate(
        paper_id=1,
        arxiv_id=arxiv_id,
        title="A Paper About RL",
        abstract="An abstract.",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}v1",
        similarity=0.87,
        rerank_score=score,
    )


class StubAnswerer:
    """Answers with whatever function the test installs, and records the questions."""

    def __init__(self) -> None:
        self.answer_fn = None
        self.questions: list[str] = []

    def answer(self, question: str) -> Answer:
        self.questions.append(question)
        return self.answer_fn(question)


@pytest.fixture
def client():
    """A client whose Answerer is whatever the test installs."""
    application = create_app()
    stub = StubAnswerer()
    application.dependency_overrides[get_answerer] = lambda: stub

    def install(answer_fn):
        stub.answer_fn = answer_fn

    with TestClient(application) as test_client:
        test_client.install = install  # type: ignore[attr-defined]
        test_client.stub = stub  # type: ignore[attr-defined]
        yield test_client


# --- answering --------------------------------------------------------------


def test_a_grounded_answer_returns_sources(client):
    client.install(
        lambda q: Answer(
            text="RL is used for alignment [2401.00001].",
            sources=[candidate()],
            abstained=False,
            best_rerank_score=4.2,
            llm_called=True,
        )
    )

    response = client.post("/ask", json={"question": "How is RL used?"})
    body = response.json()

    assert response.status_code == 200
    assert body["answer"] == "RL is used for alignment [2401.00001]."
    assert body["abstained"] is False
    assert len(body["sources"]) == 1


def test_sources_carry_everything_needed_to_verify_a_claim(client):
    client.install(lambda q: Answer(text="answer", sources=[candidate()], best_rerank_score=4.2))

    source = client.post("/ask", json={"question": "How is RL used?"}).json()["sources"][0]

    assert source["arxiv_id"] == "2401.00001"
    assert source["title"] == "A Paper About RL"
    assert source["url"] == "https://arxiv.org/abs/2401.00001"
    assert source["similarity"] == 0.87
    assert source["rerank_score"] == 4.2


def test_source_urls_point_at_the_abstract_page(client):
    """The abstract page is what a human wants to open, not the raw PDF."""
    client.install(lambda q: Answer(text="a", sources=[candidate("cs.LG/0001001")]))

    url = client.post("/ask", json={"question": "anything"}).json()["sources"][0]["url"]

    assert url == "https://arxiv.org/abs/cs.LG/0001001"


# --- abstention -------------------------------------------------------------


def test_abstaining_returns_no_sources(client):
    client.install(lambda q: Answer(text=ABSTAIN_MESSAGE, abstained=True, best_rerank_score=-8.0))

    body = client.post("/ask", json={"question": "price of rice in Dhaka"}).json()

    assert body["abstained"] is True
    assert body["sources"] == []
    assert body["answer"] == ABSTAIN_MESSAGE


def test_abstaining_is_a_200_not_an_error(client):
    """Declining to answer is a correct outcome, not a failure."""
    client.install(lambda q: Answer(text=ABSTAIN_MESSAGE, abstained=True))

    assert client.post("/ask", json={"question": "unrelated"}).status_code == 200


def test_the_deciding_score_is_exposed(client):
    """The number the abstain decision turned on should be inspectable."""
    client.install(lambda q: Answer(text=ABSTAIN_MESSAGE, abstained=True, best_rerank_score=-7.5))

    body = client.post("/ask", json={"question": "unrelated"}).json()

    assert body["best_rerank_score"] == -7.5


# --- operational failures ---------------------------------------------------


def test_a_missing_api_key_is_503_with_an_explanation(client):
    def raise_missing(question):
        raise MissingApiKey(
            "GEMINI_API_KEY is not set. Everything except POST /ask runs without it."
        )

    client.install(raise_missing)
    response = client.post("/ask", json={"question": "How is RL used?"})

    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_an_upstream_llm_failure_is_502(client):
    def raise_failure(question):
        raise AnswererError("the model returned an empty response")

    client.install(raise_failure)

    assert client.post("/ask", json={"question": "How is RL used?"}).status_code == 502


def test_an_exhausted_quota_is_503_with_retry_after(client):
    """Our upstream is out of quota: "come back later", and say when if we know."""

    def raise_limited(question):
        raise LLMRateLimited("gemini rate limit reached; retry in about 14s", retry_after=13.5)

    client.install(raise_limited)
    response = client.post("/ask", json={"question": "How is RL used?"})

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "14"
    assert "rate limit" in response.json()["detail"]


def test_a_quota_with_no_known_reset_sends_no_retry_after(client):
    def raise_limited(question):
        raise LLMRateLimited("gemini quota exhausted for today")

    client.install(raise_limited)
    response = client.post("/ask", json={"question": "How is RL used?"})

    assert response.status_code == 503
    assert "Retry-After" not in response.headers


def test_a_provider_timeout_is_504(client):
    def raise_timeout(question):
        raise LLMTimeout("gemini did not respond within 30s")

    client.install(raise_timeout)

    assert client.post("/ask", json={"question": "How is RL used?"}).status_code == 504


# --- request validation -----------------------------------------------------


def test_a_missing_question_is_rejected(client):
    assert client.post("/ask", json={}).status_code == 422


def test_an_empty_question_is_rejected(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_a_whitespace_only_question_is_rejected(client):
    """Three spaces satisfy a naive length check and mean nothing."""
    assert client.post("/ask", json={"question": "     "}).status_code == 422


def test_surrounding_whitespace_is_stripped_before_answering(client):
    client.install(lambda q: Answer(text=ABSTAIN_MESSAGE, abstained=True))

    client.post("/ask", json={"question": "  How is RL used?\n"})

    assert client.stub.questions == ["How is RL used?"]


def test_an_absurdly_long_question_is_rejected(client):
    """Bounded input; an unbounded question is an unbounded prompt."""
    assert client.post("/ask", json={"question": "x" * 5000}).status_code == 422


def test_get_is_not_allowed(client):
    assert client.get("/ask").status_code == 405
