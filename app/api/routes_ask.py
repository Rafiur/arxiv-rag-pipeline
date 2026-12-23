"""`POST /ask` — grounded question answering over the indexed papers."""

from __future__ import annotations

import math

from fastapi import APIRouter, HTTPException, status

from app.api.deps import AnswererDep
from app.rag.answerer import AnswererError, LLMRateLimited, LLMTimeout, MissingApiKey
from app.schemas import AskRequest, AskResponse, ErrorResponse, Source

router = APIRouter(tags=["rag"])


@router.post(
    "/ask",
    response_model=AskResponse,
    responses={
        status.HTTP_502_BAD_GATEWAY: {
            "model": ErrorResponse,
            "description": "The LLM provider failed or returned nothing usable.",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorResponse,
            "description": (
                "`GEMINI_API_KEY` is not configured, the provider's quota is "
                "exhausted (with `Retry-After` when it said how long), or the "
                "database is unreachable."
            ),
        },
        status.HTTP_504_GATEWAY_TIMEOUT: {
            "model": ErrorResponse,
            "description": "The LLM provider did not answer in time.",
        },
    },
)
def ask(payload: AskRequest, answerer: AnswererDep) -> AskResponse:
    """Answer a free-text question from the indexed abstracts.

    Retrieves by vector similarity, reranks with a cross-encoder, then either
    answers from the papers that clear the relevance threshold or abstains. When
    it abstains, `sources` is empty and the LLM is never called. Abstaining is a
    200: declining to answer is a correct outcome, not a failure.
    """
    try:
        result = answerer.answer(payload.question)
    except MissingApiKey as exc:
        # A configuration gap, not a bug. Say which variable, and say that the
        # rest of the system does not need it.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except LLMRateLimited as exc:
        # Our upstream is out of quota, which is "come back later" for the
        # caller — not a 429, which would say the caller sent too much.
        headers = (
            {"Retry-After": str(math.ceil(exc.retry_after))}
            if exc.retry_after is not None
            else None
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc), headers=headers
        ) from exc
    except LLMTimeout as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
    except AnswererError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=f"answering failed: {exc}"
        ) from exc

    return AskResponse(
        answer=result.text,
        sources=[
            Source(
                arxiv_id=candidate.arxiv_id,
                title=candidate.title,
                url=candidate.url,
                similarity=candidate.similarity,
                rerank_score=candidate.rerank_score,
            )
            for candidate in result.sources
        ],
        abstained=result.abstained,
        best_rerank_score=result.best_rerank_score,
    )
