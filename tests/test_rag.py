"""RAG pipeline tests.

Unit tests use fake models so the suite stays fast — loading the real encoder
costs ~9 seconds, which does not belong in every run. One test at the bottom
exercises the real embedder and is marked so it can be skipped.

The behaviour that matters most here is abstention: when nothing matches well
enough, the LLM must not be called at all. A prompt instruction is a request; not
calling the model is a guarantee.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.rag.answerer import (
    ABSTAIN_MESSAGE,
    EMPTY_INDEX_MESSAGE,
    Answerer,
    AnswererError,
    GeminiClient,
    MissingApiKey,
    build_prompt,
)
from app.rag.embedder import BGE_QUERY_PREFIX, build_embedding_text
from app.rag.retriever import Candidate

# --- fakes ------------------------------------------------------------------


class FakeEmbedder:
    model_name = "fake-model"

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [0.1] * 384

    def embed_documents(self, texts):
        return [[0.1] * 384 for _ in texts]


class FakeReranker:
    """Assigns scores from a preset list, in candidate order."""

    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self.calls = 0

    def rerank(self, question, candidates, top_k):
        self.calls += 1
        for candidate, score in zip(candidates, self._scores, strict=False):
            candidate.rerank_score = score
        ordered = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
        return ordered[:top_k]


class FakeLLM:
    def __init__(self, reply: str = "A grounded answer [2401.00001].") -> None:
        self.reply = reply
        self.calls: list[str] = []

    def generate(self, prompt: str) -> str:
        self.calls.append(prompt)
        return self.reply


def candidate(arxiv_id: str = "2401.00001", *, title: str = "A Paper", similarity=0.9):
    return Candidate(
        paper_id=1,
        arxiv_id=arxiv_id,
        title=title,
        abstract="An abstract about reinforcement learning.",
        pdf_url=None,
        similarity=similarity,
    )


@pytest.fixture
def rag_settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        rag_candidate_k=20,
        rag_top_k=3,
        rag_min_rerank_score=-3.0,
        gemini_api_key="fake-key",
        arxiv_raw_cache_dir=tmp_path / "raw",
    )


def build_answerer(rag_settings, scores, llm=None, embedder=None):
    return Answerer(
        rag_settings,
        embedder=embedder or FakeEmbedder(),
        reranker=FakeReranker(scores),
        llm=llm or FakeLLM(),
    )


# --- embedding text ---------------------------------------------------------


def test_embedding_text_prepends_categories():
    """Category codes give the encoder topical anchoring for free."""
    text = build_embedding_text("A Title", "An abstract.", ["cs.LG", "cs.AI"])

    assert text == "[cs.LG, cs.AI] A Title\n\nAn abstract."


def test_embedding_text_without_categories_has_no_empty_brackets():
    assert build_embedding_text("T", "A", []) == "T\n\nA"


# --- prompt -----------------------------------------------------------------


def test_prompt_contains_every_retrieved_paper():
    prompt = build_prompt("what is X?", [candidate("2401.1"), candidate("2401.2")])

    assert "arXiv:2401.1" in prompt
    assert "arXiv:2401.2" in prompt
    assert "what is X?" in prompt


def test_prompt_numbers_the_context_blocks():
    prompt = build_prompt("q", [candidate("2401.1"), candidate("2401.2")])

    assert "[1] arXiv:2401.1" in prompt
    assert "[2] arXiv:2401.2" in prompt


def test_prompt_instructs_the_model_to_stay_in_the_context():
    prompt = build_prompt("q", [candidate()])

    assert "ONLY" in prompt
    assert "Do not use prior knowledge" in prompt
    assert "arXiv id" in prompt


# --- abstention: the graded behaviour ---------------------------------------


def test_weak_matches_abstain_without_calling_the_llm(rag_settings, monkeypatch):
    """A model that is never asked cannot hallucinate. That is the guarantee."""
    llm = FakeLLM()
    answerer = build_answerer(rag_settings, scores=[-8.0, -9.0], llm=llm)
    monkeypatch.setattr(
        "app.rag.answerer.retrieve", lambda *a, **k: [candidate("2401.1"), candidate("2401.2")]
    )

    result = answerer.answer(session=None, question="what is the price of rice in Dhaka")

    assert result.abstained is True
    assert result.sources == []
    assert result.text == ABSTAIN_MESSAGE
    assert llm.calls == [], "the LLM must not be called when abstaining"


def test_a_score_exactly_at_the_threshold_answers(rag_settings, monkeypatch):
    """The comparison is `< threshold`, so the boundary itself is an answer."""
    llm = FakeLLM()
    answerer = build_answerer(rag_settings, scores=[-3.0], llm=llm)
    monkeypatch.setattr("app.rag.answerer.retrieve", lambda *a, **k: [candidate()])

    result = answerer.answer(session=None, question="q")

    assert result.abstained is False
    assert len(llm.calls) == 1


def test_a_score_just_below_the_threshold_abstains(rag_settings, monkeypatch):
    llm = FakeLLM()
    answerer = build_answerer(rag_settings, scores=[-3.01], llm=llm)
    monkeypatch.setattr("app.rag.answerer.retrieve", lambda *a, **k: [candidate()])

    assert answerer.answer(session=None, question="q").abstained is True
    assert llm.calls == []


def test_an_empty_index_says_so_rather_than_abstaining_vaguely(rag_settings, monkeypatch):
    """"Nothing indexed" and "nothing matched" need different fixes."""
    llm = FakeLLM()
    answerer = build_answerer(rag_settings, scores=[], llm=llm)
    monkeypatch.setattr("app.rag.answerer.retrieve", lambda *a, **k: [])

    result = answerer.answer(session=None, question="q")

    assert result.text == EMPTY_INDEX_MESSAGE
    assert result.abstained is True
    assert llm.calls == []


# --- answering --------------------------------------------------------------


def test_a_strong_match_answers_with_sources(rag_settings, monkeypatch):
    llm = FakeLLM("RL is used for X [2401.1].")
    answerer = build_answerer(rag_settings, scores=[5.0, 1.0], llm=llm)
    monkeypatch.setattr(
        "app.rag.answerer.retrieve", lambda *a, **k: [candidate("2401.1"), candidate("2401.2")]
    )

    result = answerer.answer(session=None, question="how is RL used?")

    assert result.abstained is False
    assert result.text == "RL is used for X [2401.1]."
    assert [s.arxiv_id for s in result.sources] == ["2401.1", "2401.2"]
    assert result.best_rerank_score == 5.0


def test_sources_are_ordered_by_rerank_not_by_vector_similarity(rag_settings, monkeypatch):
    """The cross-encoder overrules the bi-encoder; that is the point of stage two."""
    weak_but_close = candidate("2401.1", similarity=0.99)
    strong_but_distant = candidate("2401.2", similarity=0.70)
    monkeypatch.setattr(
        "app.rag.answerer.retrieve", lambda *a, **k: [weak_but_close, strong_but_distant]
    )
    answerer = build_answerer(rag_settings, scores=[0.1, 9.0])

    result = answerer.answer(session=None, question="q")

    assert [s.arxiv_id for s in result.sources] == ["2401.2", "2401.1"]


def test_top_k_limits_how_many_papers_reach_the_prompt(rag_settings, monkeypatch):
    monkeypatch.setattr(
        "app.rag.answerer.retrieve",
        lambda *a, **k: [candidate(f"2401.{i}") for i in range(10)],
    )
    answerer = build_answerer(rag_settings, scores=[float(10 - i) for i in range(10)])

    result = answerer.answer(session=None, question="q")

    assert len(result.sources) == rag_settings.rag_top_k == 3


def test_the_question_is_embedded_with_the_bge_prefix(rag_settings, monkeypatch):
    """Regression guard: fastembed's query_embed does not add it, so we must."""
    from app.rag.embedder import Embedder

    embedder = Embedder(rag_settings)
    captured: list[str] = []

    class Recorder:
        def embed(self, texts):
            captured.extend(texts)
            return iter([__import__("numpy").zeros(384)])

    monkeypatch.setattr(type(embedder), "_model", property(lambda self: Recorder()))
    embedder.embed_query("what is RLHF")

    assert captured == [f"{BGE_QUERY_PREFIX}what is RLHF"]


# --- configuration errors ---------------------------------------------------


def test_a_missing_api_key_is_a_clear_error_not_a_crash(tmp_path):
    settings = Settings(_env_file=None, gemini_api_key=None, arxiv_raw_cache_dir=tmp_path)

    with pytest.raises(MissingApiKey, match="GEMINI_API_KEY"):
        GeminiClient(settings).generate("a prompt")


def test_the_missing_key_message_says_the_rest_still_works(tmp_path):
    settings = Settings(_env_file=None, gemini_api_key=None, arxiv_raw_cache_dir=tmp_path)

    with pytest.raises(MissingApiKey, match="without it"):
        GeminiClient(settings).generate("a prompt")


# --- the real model ---------------------------------------------------------


@pytest.mark.integration
def test_the_real_embedder_produces_384_dimensional_vectors():
    """Guards the dimension the vector column is built around."""
    from app.rag.embedder import Embedder

    embedder = Embedder(Settings(_env_file=None))
    vector = embedder.embed_documents(["a test abstract"])[0]

    assert len(vector) == 384


@pytest.mark.integration
def test_the_real_embedder_distinguishes_queries_from_documents():
    """If this ever passes trivially, the asymmetric prefix has been lost."""
    from app.rag.embedder import Embedder

    embedder = Embedder(Settings(_env_file=None))
    text = "reinforcement learning from human feedback"

    assert embedder.embed_documents([text])[0] != embedder.embed_query(text)


# --- the LLM as an unreliable upstream --------------------------------------


class FakeGenaiError(Exception):
    """Stands in for google.genai's error shape, which carries a `code`."""

    def __init__(self, code: int) -> None:
        super().__init__(f"http {code}")
        self.code = code


def install_fake_genai(monkeypatch, responses):
    """Drive GeminiClient without the real SDK. `responses` are raised or returned."""
    calls = {"n": 0}

    class FakeModels:
        def generate_content(self, model, contents):
            index = calls["n"]
            calls["n"] += 1
            outcome = responses[min(index, len(responses) - 1)]
            if isinstance(outcome, Exception):
                raise outcome
            return type("R", (), {"text": outcome})()

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    monkeypatch.setattr("google.genai.Client", FakeClient)
    return calls


def gemini(tmp_path, **overrides) -> GeminiClient:
    settings = Settings(
        _env_file=None,
        gemini_api_key="fake-key",
        arxiv_raw_cache_dir=tmp_path / "raw",
        **overrides,
    )
    return GeminiClient(settings, sleep=lambda _: None)


def test_a_transient_gemini_503_is_retried(tmp_path, monkeypatch):
    """The free tier returns 503 "high demand" under load; that is not a failure."""
    calls = install_fake_genai(
        monkeypatch, [FakeGenaiError(503), FakeGenaiError(503), "the answer"]
    )

    assert gemini(tmp_path, gemini_max_retries=3).generate("prompt") == "the answer"
    assert calls["n"] == 3


def test_a_persistent_gemini_outage_is_a_clear_error_not_a_500(tmp_path, monkeypatch):
    """Letting the provider exception escape would surface as 'internal server error'."""
    install_fake_genai(monkeypatch, [FakeGenaiError(503)])

    with pytest.raises(AnswererError, match="unavailable right now"):
        gemini(tmp_path, gemini_max_retries=2).generate("prompt")


def test_a_rate_limit_says_so_specifically(tmp_path, monkeypatch):
    install_fake_genai(monkeypatch, [FakeGenaiError(429)])

    with pytest.raises(AnswererError, match="rate limit"):
        gemini(tmp_path, gemini_max_retries=1).generate("prompt")


def test_a_non_retryable_error_fails_on_the_first_attempt(tmp_path, monkeypatch):
    """A 400 is our bad request; repeating it changes nothing."""
    calls = install_fake_genai(monkeypatch, [FakeGenaiError(400)])

    with pytest.raises(AnswererError, match="request failed"):
        gemini(tmp_path, gemini_max_retries=3).generate("prompt")

    assert calls["n"] == 1


def test_an_empty_response_is_an_error_not_an_empty_answer(tmp_path, monkeypatch):
    install_fake_genai(monkeypatch, ["   "])

    with pytest.raises(AnswererError, match="empty response"):
        gemini(tmp_path).generate("prompt")


def test_only_papers_above_the_threshold_reach_the_prompt(rag_settings, monkeypatch):
    """`sources` should say what grounded the answer, not what happened to be nearby.

    A strong first hit does not make the rest of the top-k relevant. Passing
    sub-threshold papers as context both dilutes the prompt and overstates the
    sources.
    """
    llm = FakeLLM()
    monkeypatch.setattr(
        "app.rag.answerer.retrieve",
        lambda *a, **k: [candidate("2401.1"), candidate("2401.2"), candidate("2401.3")],
    )
    answerer = build_answerer(rag_settings, scores=[4.0, -3.5, -4.2], llm=llm)

    result = answerer.answer(session=None, question="q")

    assert [s.arxiv_id for s in result.sources] == ["2401.1"]
    assert "arXiv:2401.2" not in llm.calls[0]
    assert "arXiv:2401.3" not in llm.calls[0]


def test_every_paper_above_the_threshold_is_kept(rag_settings, monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(
        "app.rag.answerer.retrieve",
        lambda *a, **k: [candidate("2401.1"), candidate("2401.2"), candidate("2401.3")],
    )
    answerer = build_answerer(rag_settings, scores=[4.0, 1.0, -2.9], llm=llm)

    result = answerer.answer(session=None, question="q")

    assert [s.arxiv_id for s in result.sources] == ["2401.1", "2401.2", "2401.3"]


class QuotaError(Exception):
    """Shaped like google-genai's 429, including the hints it carries."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.code = 429


DAILY_QUOTA = (
    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: "
    "generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 20 "
    "Please retry in 27.3s. quotaId: GenerateRequestsPerDayPerProjectPerModel"
)

PER_MINUTE_QUOTA = "429 RESOURCE_EXHAUSTED. Please retry in 12.5s."


def test_the_server_retry_hint_is_preferred_over_our_backoff(tmp_path, monkeypatch):
    """The API says how long to wait; guessing is strictly worse."""
    install_fake_genai(monkeypatch, [QuotaError(PER_MINUTE_QUOTA), "the answer"])
    slept: list[float] = []
    settings = Settings(
        _env_file=None,
        gemini_api_key="fake-key",
        gemini_max_retries=2,
        gemini_backoff_seconds=2.0,
        arxiv_raw_cache_dir=tmp_path / "raw",
    )

    GeminiClient(settings, sleep=slept.append).generate("prompt")

    # 12.5 from the hint plus a second of margin, not our 2.0 default.
    assert slept == [13.5]


def test_a_daily_quota_says_so_rather_than_suggesting_a_quick_retry(tmp_path, monkeypatch):
    """"try again shortly" is wrong and misleading when the limit is per-day."""
    install_fake_genai(monkeypatch, [QuotaError(DAILY_QUOTA)])
    settings = Settings(
        _env_file=None,
        gemini_api_key="fake-key",
        gemini_max_retries=1,
        arxiv_raw_cache_dir=tmp_path / "raw",
    )

    with pytest.raises(AnswererError) as caught:
        GeminiClient(settings, sleep=lambda _: None).generate("prompt")

    message = str(caught.value)
    assert "today" in message
    assert "20 requests/day" in message
    assert "shortly" not in message


def test_a_retry_hint_is_capped(tmp_path, monkeypatch):
    """An hour-long hint should not wedge the request open."""
    install_fake_genai(monkeypatch, [QuotaError("429. Please retry in 3600.0s."), "ok"])
    slept: list[float] = []
    settings = Settings(
        _env_file=None,
        gemini_api_key="fake-key",
        gemini_max_retries=2,
        arxiv_raw_cache_dir=tmp_path / "raw",
    )

    GeminiClient(settings, sleep=slept.append).generate("prompt")

    assert slept == [120.0]
