"""The `arxiv-pipeline` command line, end to end against a real database.

The arXiv client is replaced with one that serves the saved fixture page, and
the embedding model with a fake, so these run offline. Everything between the
command and the rows it writes — option parsing, the parser, the upsert, the
exit codes an operator's scripts depend on — is real.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest
from sqlalchemy import func, select
from typer.testing import CliRunner

from app.arxiv.client import ArxivClientError, FeedPage
from app.db import get_engine, get_session_factory, session_scope
from app.ingest import cli
from app.models import Paper, PaperEmbedding
from app.rag.indexer import reindex

from .helpers import FakeEmbedder

pytestmark = pytest.mark.integration

SAMPLE = (Path(__file__).parent / "fixtures" / "arxiv_sample.xml").read_text(encoding="utf-8")
SAMPLE_ENTRIES = 5

runner = CliRunner()


class FakeArxivClient:
    """Serves the fixture page, then optionally fails the way a throttled run does."""

    pages: ClassVar[list[FeedPage | Exception]] = []
    user_agent = "test-agent"

    def __init__(self, settings, *, use_cache: bool = True) -> None:
        self.use_cache = use_cache

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> None:
        pass

    def iter_pages(self, target_count=None, page_size=None, start=0):
        for page in self.pages:
            if isinstance(page, Exception):
                raise page
            yield page


def sample_page(start: int = 0) -> FeedPage:
    return FeedPage(
        raw_xml=SAMPLE, total_results=SAMPLE_ENTRIES, entry_count=SAMPLE_ENTRIES, start=start
    )


@pytest.fixture
def database(db_session, database_url, monkeypatch):
    """Point the CLI at the test database and the fake arXiv client."""
    monkeypatch.setattr(cli, "session_scope", lambda: session_scope(database_url))
    monkeypatch.setattr(cli, "ArxivClient", FakeArxivClient)
    monkeypatch.setattr(
        cli, "run_reindex", lambda session, **kw: reindex(session, embedder=FakeEmbedder(), **kw)
    )
    FakeArxivClient.pages = [sample_page()]
    yield db_session
    # The CLI's sessions came from a cached engine; close its connections so
    # nothing is left holding the test database open.
    get_engine(database_url).dispose()
    get_session_factory.cache_clear()
    get_engine.cache_clear()


def papers(session) -> int:
    session.rollback()  # see what the CLI's own transaction committed
    return session.scalar(select(func.count()).select_from(Paper)) or 0


# --- ingest -----------------------------------------------------------------


def test_ingest_stores_what_the_feed_contains(database):
    result = runner.invoke(cli.app, ["ingest"])

    assert result.exit_code == 0, result.output
    assert papers(database) == SAMPLE_ENTRIES
    assert "inserted" in result.output


def test_a_second_ingest_reports_everything_unchanged(database):
    runner.invoke(cli.app, ["ingest"])

    result = runner.invoke(cli.app, ["ingest"])

    assert result.exit_code == 0
    assert papers(database) == SAMPLE_ENTRIES
    unchanged = next(line for line in result.output.splitlines() if "unchanged" in line)
    assert unchanged.split()[-1] == str(SAMPLE_ENTRIES)


def test_a_fetch_failure_keeps_what_arrived_and_exits_non_zero(database):
    """A throttled run at page seven must not discard pages one to six — and must
    not exit 0, or a scheduler would record a partial dataset as a success."""
    FakeArxivClient.pages = [
        sample_page(),
        ArxivClientError("arXiv request failed after 5 attempts (start=5)", start=5),
    ]

    result = runner.invoke(cli.app, ["ingest"])

    assert result.exit_code == 1
    assert papers(database) == SAMPLE_ENTRIES
    assert "start=5" in result.output


def test_an_ingest_that_fetches_nothing_is_a_failure(database):
    FakeArxivClient.pages = []

    result = runner.invoke(cli.app, ["ingest"])

    assert result.exit_code == 1
    assert papers(database) == 0


def test_an_unparseable_page_is_reported_without_losing_the_others(database):
    broken = FeedPage(raw_xml="<feed><entry>", total_results=10, entry_count=1, start=5)
    FakeArxivClient.pages = [sample_page(), broken]

    result = runner.invoke(cli.app, ["ingest"])

    assert result.exit_code == 0
    assert papers(database) == SAMPLE_ENTRIES
    assert "did not parse" in result.output


# --- reindex, status, reset -------------------------------------------------


def test_reindex_embeds_what_ingest_stored(database):
    runner.invoke(cli.app, ["ingest"])

    result = runner.invoke(cli.app, ["reindex"])

    assert result.exit_code == 0, result.output
    database.rollback()
    assert database.scalar(select(func.count()).select_from(PaperEmbedding)) == SAMPLE_ENTRIES


def test_status_reports_the_stored_corpus(database):
    runner.invoke(cli.app, ["ingest"])

    result = runner.invoke(cli.app, ["status"])

    assert result.exit_code == 0, result.output
    rows = dict(line.strip().split("  ", 1) for line in result.output.splitlines() if line.strip())
    assert rows["papers"].strip() == str(SAMPLE_ENTRIES)
    assert rows["awaiting embedding"].strip() == str(SAMPLE_ENTRIES)


def test_reset_refuses_without_confirmation(database):
    """Deleting the dataset is never the default outcome of a mistyped command."""
    runner.invoke(cli.app, ["ingest"])

    result = runner.invoke(cli.app, ["reset"])

    assert result.exit_code == 1
    assert papers(database) == SAMPLE_ENTRIES


def test_reset_wipes_the_dataset_and_keeps_the_page_cache(database):
    runner.invoke(cli.app, ["ingest"])

    result = runner.invoke(cli.app, ["reset", "--yes"])

    assert result.exit_code == 0, result.output
    assert papers(database) == 0
    assert "cache kept" in result.output


# --- probe ------------------------------------------------------------------


def test_probe_saves_the_first_page_and_touches_no_database(database, tmp_path):
    out = tmp_path / "nested" / "page.xml"

    result = runner.invoke(cli.app, ["probe", "--out", str(out)])

    assert result.exit_code == 0, result.output
    assert out.read_text(encoding="utf-8") == SAMPLE
    assert papers(database) == 0
