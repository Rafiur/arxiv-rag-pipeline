"""Pydantic request and response models.

Typed responses rather than bare dicts, so `/docs` documents actual shapes and a
field that silently changes name breaks a test instead of a caller's chart.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints


class ErrorResponse(BaseModel):
    """The body of every non-2xx response this API produces itself."""

    detail: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = Field(
        description="`ok` when the database is reachable, `degraded` otherwise."
    )
    database: Literal["up", "down"]
    papers: int
    embedded: int = Field(
        description=(
            "Papers whose embedding matches their current text and the configured "
            "model — the ones retrieval can actually use."
        )
    )
    awaiting_embedding: int
    embedding_model: str
    version: str


class PapersOverTimePoint(BaseModel):
    period: date = Field(
        description="Start of the bucket in UTC: the 1st for months, Jan 1st for years."
    )
    category: str
    count: int


class CategoryCount(BaseModel):
    code: str
    paper_count: int


class AuthorCount(BaseModel):
    full_name: str
    paper_count: int


class AuthorsPerPaperBucket(BaseModel):
    author_count: int
    papers: int


class AuthorsPerPaperResponse(BaseModel):
    average: float | None = Field(description="None when there are no papers.")
    median: float | None
    histogram: list[AuthorsPerPaperBucket]


class AskRequest(BaseModel):
    # Stripped before the length check, so a question of three spaces is
    # rejected rather than embedded.
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=3, max_length=2000)
    ] = Field(
        description="A free-text question about the indexed papers.",
        examples=["What approaches are used for chain-of-thought monitoring?"],
    )


class Source(BaseModel):
    """A paper that grounded the answer."""

    arxiv_id: str
    title: str
    url: str
    similarity: float = Field(description="Cosine similarity from the vector search stage.")
    rerank_score: float | None = Field(
        default=None,
        description=(
            "Cross-encoder relevance logit; higher is more relevant. Only comparable "
            "within one rerank model. Sources are the papers at or above the "
            "configured abstain threshold."
        ),
    )


class AskResponse(BaseModel):
    answer: str
    sources: list[Source] = Field(
        default_factory=list, description="Empty when the question was abstained on."
    )
    abstained: bool = Field(
        default=False, description="True when no paper matched well enough to answer from."
    )
    best_rerank_score: float | None = Field(
        default=None, description="The score the abstain decision turned on."
    )
