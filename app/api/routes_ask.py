"""`POST /ask` — grounded question answering over the indexed papers."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status

from app.api.deps import SessionDep
from app.rag.answerer import Answerer, AnswererError, MissingApiKey
from app.schemas import AskRequest, AskResponse, Source

logger = logging.getLogger(__name__)

router = APIRouter(tags=["rag"])


@router.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, session: SessionDep) -> AskResponse:
    """Answer a free-text question from the indexed abstracts.

    Retrieves by vector similarity, reranks with a cross-encoder, then either
    answers from the top papers or abstains. When it abstains, `sources` is empty
    and the LLM is never called.
    """
    answerer = Answerer()
    try:
        result = answerer.answer(session, payload.question)
    except MissingApiKey as exc:
        # A configuration gap, not a bug. Say which variable, and say that the
        # rest of the system does not need it.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except AnswererError as exc:
        logger.error("answering failed: %s", exc)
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
