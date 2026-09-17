from __future__ import annotations

import pytest

from app.config import Settings

# Re-exported so the integration tests can request them as ordinary fixtures.
from .dbfixtures import database_url, db_session  # noqa: F401


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings for unit tests: no .env file, no network, no waiting.

    The raw-page cache points at a tmp directory. Without that, every client
    constructed in a test would write pages into the real `data/raw`.
    """
    return Settings(
        _env_file=None,
        arxiv_api_url="https://export.arxiv.org/api/query",
        arxiv_categories=["cs.AI", "cs.LG"],
        arxiv_min_request_interval=3.0,
        arxiv_max_retries=3,
        arxiv_backoff_base_seconds=30.0,
        arxiv_contact_email=None,
        arxiv_raw_cache_dir=tmp_path / "raw",
    )
