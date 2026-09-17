"""Pydantic response models.

Typed responses rather than bare dicts, so `/docs` documents actual shapes and a
field that silently changes name breaks a test instead of a caller's chart.
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(description="`ok` when the database is reachable, `degraded` otherwise.")
    database: str = Field(description="`up` or `down`.")
    papers: int
    embedded: int = Field(description="Papers with a current embedding.")
    awaiting_embedding: int
    embedding_model: str
    version: str


class PapersOverTimePoint(BaseModel):
    period: date = Field(description="Start of the bucket: the 1st for months, Jan 1st for years.")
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


class IngestedSummary(BaseModel):
    """Corpus freshness, reported by `/health` callers that want more than a ping."""

    earliest_published: datetime | None
    latest_published: datetime | None
    last_ingested_at: datetime | None
