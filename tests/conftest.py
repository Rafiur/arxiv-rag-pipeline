from __future__ import annotations

import pytest

from app.config import Settings


@pytest.fixture
def settings() -> Settings:
    """Settings for unit tests: no .env file, no network, no waiting."""
    return Settings(
        _env_file=None,
        arxiv_api_url="https://export.arxiv.org/api/query",
        arxiv_categories=["cs.AI", "cs.LG"],
        arxiv_min_request_interval=3.0,
        arxiv_max_attempts=3,
        arxiv_contact_email=None,
    )
