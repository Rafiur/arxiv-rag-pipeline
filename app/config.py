"""Application settings, read once from the environment.

Every tunable in `.env.example` has a field here. Nothing in the codebase reads
`os.environ` directly; it all goes through `get_settings()`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Database ---
    database_url: str = "postgresql+psycopg://arxiv:change-me@db:5432/arxiv"
    # Pool sizing. Postgres here allows 100 connections with 3 reserved, and each
    # worker process holds its own pool of up to (size + overflow). At 5 + 10 that
    # is 15 per process, so six workers would saturate the server - worth raising
    # POSTGRES max_connections before scaling workers past that.
    db_pool_size: int = 5
    db_max_overflow: int = 10
    # Fail a checkout rather than hang forever when the pool is drained: a request
    # queued behind an exhausted pool is a request the client has already given up on.
    db_pool_timeout: float = 30.0
    # Recycle connections older than this. The default is -1, meaning never, which
    # leaves connections to be killed silently by proxies, NAT tables or a server
    # idle timeout and rediscovered as errors. 30 minutes sits comfortably under
    # the usual infrastructure timeouts.
    db_pool_recycle: int = 1800

    # --- arXiv ingestion ---
    arxiv_api_url: str = "https://export.arxiv.org/api/query"
    # NoDecode: without it pydantic-settings JSON-decodes list fields read from the
    # environment before any validator runs, and "cs.AI,cs.LG,cs.CL" is not JSON.
    arxiv_categories: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["cs.AI", "cs.LG", "cs.CL"]
    )
    arxiv_target_count: int = 1200
    arxiv_page_size: int = 100
    # 5s rather than the documented 3s minimum. The API has been returning 429s to
    # clients honouring 3s, so the extra margin is cheap insurance: 12 requests for
    # the full dataset is still under a minute either way.
    arxiv_min_request_interval: float = 5.0
    # Total attempts per page, first try included.
    arxiv_max_retries: int = 5
    # Throttle backoff starts here and doubles: 30s, 60s, 120s, 240s. Used only when
    # the response carries no Retry-After header.
    arxiv_backoff_base_seconds: float = 30.0
    # arXiv stalls for 10-20s before answering when it is throttling you, so the
    # read timeout has to be generous enough not to turn that into a transport error.
    arxiv_timeout: float = 60.0
    arxiv_contact_email: str | None = None
    # Raw feed pages are written here on first fetch and re-read on later runs, so
    # rebuilding the dataset during development costs no upstream requests at all.
    arxiv_raw_cache_dir: Path = Path("data/raw")

    # --- Embeddings ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    # bge-reranker-base is 1.04 GB in this fastembed build; the jina turbo model
    # is 0.15 GB and still a real cross-encoder. Image size a reviewer has to
    # pull matters more here than the last few points of ranking quality.
    rerank_model: str = "jinaai/jina-reranker-v1-turbo-en"

    # --- LLM ---
    gemini_api_key: str | None = None
    # An alias rather than a pinned version, deliberately. `gemini-2.5-flash` was
    # this default until it started returning 404 - Google retires named models,
    # and a pinned default rots into a hard failure for anyone cloning the repo.
    # The lite tier also carries a far larger free-tier daily allowance than the
    # premium flash models, which cap at 20 requests/day and are trivial to
    # exhaust while testing.
    gemini_model: str = "gemini-flash-lite-latest"
    # The free tier returns 503 "high demand" under load. Transient, so worth
    # retrying rather than failing the request outright.
    gemini_max_retries: int = 3
    gemini_backoff_seconds: float = 2.0

    # --- RAG ---
    rag_candidate_k: int = 20
    rag_top_k: int = 5
    # Measured, not assumed. sigmoid(0)=0.5 makes zero a tempting boundary, but
    # calibration against real questions put the separation near -3: jina-turbo
    # scores relevant matches in [-2.1, +0.8] and irrelevant ones in [-4.8, -4.5]
    # on this corpus. Re-run scripts/calibrate.py whenever the corpus changes
    # materially - this value is corpus-dependent and the README says so.
    rag_min_rerank_score: float = -3.0

    # --- App ---
    log_level: str = "INFO"

    @field_validator("arxiv_categories", mode="before")
    @classmethod
    def _split_categories(cls, value: object) -> object:
        """Accept the comma-separated form used in `.env` (``cs.AI,cs.LG,cs.CL``)."""
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @field_validator("arxiv_contact_email", "gemini_api_key", mode="before")
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        """`.env` carries these as empty strings when unset; treat that as absent."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def arxiv_search_query(self) -> str:
        """The arXiv `search_query` covering every configured category."""
        return " OR ".join(f"cat:{code}" for code in self.arxiv_categories)


@lru_cache
def get_settings() -> Settings:
    return Settings()
