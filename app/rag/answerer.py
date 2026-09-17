"""Retrieve, rerank, then abstain or answer.

Stage three of three, and the one the brief grades hardest: *handle the
no-good-match case honestly rather than hallucinating*. Two layers do that.

**Before the LLM.** If the best rerank score falls below `RAG_MIN_RERANK_SCORE`,
the answer is a plain "the indexed papers don't cover this", `sources` is empty,
and **Gemini is never called**. A model that is never asked cannot invent an
answer, which is a stronger guarantee than any instruction in a prompt.

**Inside the prompt.** The model is told to answer only from the numbered context
blocks, to cite papers by arXiv id, and to say so when the context does not
support an answer.

**Why the threshold sits on the rerank score.** bge cosine similarities are
compressed into a narrow high band — unrelated text still scores around 0.6–0.7 —
so any cutoff there is arbitrary and fragile. Cross-encoder logits are centred
near zero, where `sigmoid(0) = 0.5` means "as likely relevant as not". That gives
a threshold with a meaning you can defend instead of a tuned magic number. It is
still calibrated against real questions; see `scripts/calibrate.py` and the README.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.rag.embedder import Embedder, get_embedder
from app.rag.reranker import Reranker, get_reranker
from app.rag.retriever import Candidate, retrieve

logger = logging.getLogger(__name__)

ABSTAIN_MESSAGE = (
    "The indexed papers don't cover this question. Nothing in the corpus was a "
    "close enough match to answer from, so rather than guess: no answer."
)

EMPTY_INDEX_MESSAGE = (
    "No papers have been embedded yet, so there is nothing to search. "
    "Run the ingest and reindex commands first."
)

PROMPT_TEMPLATE = """You are answering questions about a corpus of arXiv papers.

Use ONLY the numbered context blocks below. Do not use prior knowledge, and do
not infer beyond what the blocks state.

Rules:
- Cite the papers you use by their arXiv id, like [{example_id}].
- If the context does not contain enough to answer, say exactly that. Do not
  guess, and do not pad the answer with general background.
- Be concise and concrete. Prefer the papers' own terms over paraphrase.

Context:
{context}

Question: {question}

Answer:"""


class AnswererError(RuntimeError):
    """The answer could not be produced for an operational reason."""


class MissingApiKey(AnswererError):
    """`GEMINI_API_KEY` is not configured."""


@dataclass
class Answer:
    text: str
    sources: list[Candidate] = field(default_factory=list)
    abstained: bool = False
    # Kept for the response body and the logs: it is the number the abstain
    # decision turned on, so it should be inspectable.
    best_rerank_score: float | None = None
    llm_called: bool = False


def build_prompt(question: str, candidates: Sequence[Candidate]) -> str:
    """Numbered context blocks, each labelled with its arXiv id."""
    blocks = [
        f"[{index}] arXiv:{candidate.arxiv_id}\nTitle: {candidate.title}\n"
        f"Abstract: {candidate.abstract}"
        for index, candidate in enumerate(candidates, start=1)
    ]
    example_id = candidates[0].arxiv_id if candidates else "2401.12345"
    return PROMPT_TEMPLATE.format(
        context="\n\n".join(blocks), question=question, example_id=example_id
    )


# Gemini's free tier returns these under load. Transient — worth another go.
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


class GeminiClient:
    """Thin wrapper over `google-genai`, injected so tests need no key.

    Treats the LLM as what it is: an unreliable upstream. A 503 "high demand"
    from the free tier is common enough that failing the whole request on the
    first one would make `/ask` feel broken when it is merely busy. Retries with
    backoff, then surfaces a specific error rather than letting a provider
    exception escape as an anonymous 500.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings or get_settings()
        self._sleep = sleep

    def generate(self, prompt: str) -> str:
        api_key = self._settings.gemini_api_key
        if not api_key:
            raise MissingApiKey(
                "GEMINI_API_KEY is not set. Everything except POST /ask runs "
                "without it; set it in .env to enable answering."
            )

        from google import genai

        client = genai.Client(api_key=api_key)
        attempts = self._settings.gemini_max_retries
        last_error: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                response = client.models.generate_content(
                    model=self._settings.gemini_model,
                    contents=prompt,
                )
            except Exception as exc:  # noqa: BLE001 - provider exception hierarchy
                status = _status_of(exc)
                last_error = exc
                # Log the provider's own message, not just our summary of it: the
                # detail carries the quota id and a retry hint, and losing it means
                # debugging a rate limit by guessing at which limit was hit.
                logger.warning(
                    "gemini attempt %d/%d failed (http %s): %s",
                    attempt,
                    attempts,
                    status,
                    exc,
                )
                if status in _RETRYABLE_STATUSES and attempt < attempts:
                    # The API often says exactly how long to wait. Prefer that to
                    # our own guess.
                    hinted = _retry_delay_of(exc)
                    delay = (
                        hinted
                        if hinted is not None
                        else self._settings.gemini_backoff_seconds * (2.0 ** (attempt - 1))
                    )
                    logger.info("retrying in %.1fs%s", delay, " (server hint)" if hinted else "")
                    self._sleep(delay)
                    continue
                raise AnswererError(_describe(exc, status)) from exc

            text = (response.text or "").strip()
            if not text:
                raise AnswererError("the model returned an empty response")
            return text

        raise AnswererError(
            f"gemini did not respond after {attempts} attempts: {last_error}"
        )


def _status_of(exc: Exception) -> int | None:
    """The HTTP status behind a provider exception, when there is one."""
    for attribute in ("code", "status_code"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value
    return None


_RETRY_HINT = re.compile(r"retry in ([0-9.]+)s", re.IGNORECASE)
_QUOTA_LIMIT = re.compile(r"limit:\s*(\d+)", re.IGNORECASE)


def _retry_delay_of(exc: Exception) -> float | None:
    """The server's own "please retry in Ns" hint, when it gives one."""
    match = _RETRY_HINT.search(str(exc))
    if match is None:
        return None
    try:
        # A little margin: retrying at exactly the boundary tends to fail again.
        return min(float(match.group(1)) + 1.0, 120.0)
    except ValueError:
        return None


def _describe(exc: Exception, status: int | None) -> str:
    """A message that says what to do, not just that something went wrong."""
    if status == 429:
        text = str(exc)
        detail = "gemini quota exhausted"
        limit = _QUOTA_LIMIT.search(text)
        if "PerDay" in text or "per day" in text.lower():
            detail += f" for today (free-tier limit {limit.group(1)} requests/day)" if limit else (
                " for today (free-tier daily limit)"
            )
            return f"{detail}; it resets on Google's daily schedule"
        hint = _retry_delay_of(exc)
        when = f"retry in about {hint:.0f}s" if hint else "try again shortly"
        return f"gemini rate limit reached; {when}"
    if status in _RETRYABLE_STATUSES:
        return f"gemini is unavailable right now (http {status}); try again shortly"
    return f"gemini request failed: {exc}"


class Answerer:
    """The full pipeline: embed the question, retrieve, rerank, abstain or answer."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        llm: GeminiClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embedder = embedder or get_embedder()
        self._reranker = reranker or get_reranker()
        self._llm = llm or GeminiClient(self._settings)

    def answer(self, session: Session, question: str) -> Answer:
        candidates = retrieve(
            session,
            self._embedder.embed_query(question),
            limit=self._settings.rag_candidate_k,
        )
        if not candidates:
            # Nothing embedded at all. Distinct from "nothing matched", and the
            # fix is different, so the message is too.
            logger.info("no embeddings in the index")
            return Answer(text=EMPTY_INDEX_MESSAGE, abstained=True)

        top = self._reranker.rerank(question, candidates, top_k=self._settings.rag_top_k)
        best = top[0].rerank_score if top else None

        threshold = self._settings.rag_min_rerank_score
        # The threshold decides which papers are relevant, not merely whether any
        # are. Keeping the whole top-k once the best clears it would put papers
        # the reranker judged irrelevant into the prompt and then report them as
        # sources — and `sources` is supposed to say what grounded the answer.
        relevant = [c for c in top if (c.rerank_score or 0.0) >= threshold]

        if not relevant:
            logger.info(
                "abstaining: best rerank score %.4f is below the threshold %.4f",
                best or 0.0,
                threshold,
            )
            return Answer(text=ABSTAIN_MESSAGE, abstained=True, best_rerank_score=best)

        if len(relevant) < len(top):
            logger.info(
                "dropped %d candidate(s) below the threshold; %d paper(s) in context",
                len(top) - len(relevant),
                len(relevant),
            )

        top = relevant
        prompt = build_prompt(question, top)
        logger.info("calling %s with %d context block(s)", self._settings.gemini_model, len(top))
        return Answer(
            text=self._llm.generate(prompt),
            sources=top,
            abstained=False,
            best_rerank_score=best,
            llm_called=True,
        )
