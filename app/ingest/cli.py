"""Command line entry point for ingestion.

Five commands:

* `probe`   — exercise the arXiv client without touching the database
* `ingest`  — fetch, parse and upsert; safe to re-run
* `reindex` — embed papers that need it
* `status`  — what is currently stored
* `reset`   — wipe the dataset so a fresh import can be run from scratch

Installed as `arxiv-pipeline`; `python -m app.ingest.cli` is equivalent.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import typer
from sqlalchemy import func, select, text

from app.arxiv.client import ArxivClient, ArxivClientError
from app.arxiv.parser import ArxivParseError, PaperRecord, parse_feed
from app.config import get_settings
from app.db import session_scope
from app.ingest.pipeline import upsert_records
from app.logging_conf import configure_logging
from app.models import Author, Category, Paper
from app.rag.indexer import count_current
from app.rag.indexer import reindex as run_reindex

logger = logging.getLogger(__name__)

app = typer.Typer(
    add_completion=False,
    help="Ingest arXiv papers into Postgres.",
)


@app.callback()
def main() -> None:
    """arxiv-rag-pipeline ingestion commands."""


@app.command()
def probe(
    pages: int = typer.Option(1, min=1, help="How many pages to fetch."),
    page_size: int = typer.Option(10, min=1, max=100, help="Entries per page."),
    out: Path | None = typer.Option(
        None,
        help="Write the first page's raw Atom XML here (used as the parser test fixture).",
    ),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        help="Ignore cached pages and fetch live. The cache is still updated.",
    ),
) -> None:
    """Fetch live pages from arXiv and report what came back.

    Verifies connectivity, throttling and pagination without touching a database.
    """
    settings = get_settings()
    configure_logging(settings.log_level)

    typer.echo(f"query      : {settings.arxiv_search_query}")
    typer.echo(f"endpoint   : {settings.arxiv_api_url}")
    suffix = "  (bypassed by --refresh)" if refresh else ""
    typer.echo(f"cache      : {settings.arxiv_raw_cache_dir}{suffix}")

    fetched = 0
    saved = False

    try:
        with ArxivClient(settings, use_cache=not refresh) as client:
            typer.echo(f"user-agent : {client.user_agent}")
            typer.echo("")
            for index, page in enumerate(
                client.iter_pages(target_count=pages * page_size, page_size=page_size), start=1
            ):
                # Written as soon as it arrives: a later page hitting arXiv's rate
                # limit should not throw away a feed we already have in hand.
                if out is not None and not saved:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(page.raw_xml, encoding="utf-8")
                    saved = True
                    typer.echo(f"wrote {out} ({len(page.raw_xml)} bytes)")
                fetched += page.entry_count
                typer.echo(
                    f"page {index}: start={page.start} entries={page.entry_count} "
                    f"of {page.total_results} available"
                )
    except ArxivClientError as exc:
        typer.echo("")
        typer.echo(f"stopped early: {exc}", err=True)
        typer.echo(f"fetched {fetched} entries before failing")
        raise typer.Exit(code=1) from exc

    typer.echo("")
    typer.echo(f"fetched {fetched} entries")

    if out is not None and not saved:
        typer.echo("nothing fetched, so nothing written", err=True)
        raise typer.Exit(code=1)


@app.command()
def ingest(
    target: int | None = typer.Option(
        None, help="How many papers to aim for. Defaults to ARXIV_TARGET_COUNT."
    ),
    page_size: int | None = typer.Option(
        None, min=1, max=2000, help="Entries per request. Defaults to ARXIV_PAGE_SIZE."
    ),
    start: int = typer.Option(
        0, min=0, help="Resume from this offset, as reported by a failed run."
    ),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore cached pages and fetch live."),
) -> None:
    """Fetch papers from arXiv and upsert them.

    Safe to re-run: papers are keyed on their version-stripped arXiv id, so a
    second run updates what changed and leaves everything else alone.
    """
    settings = get_settings()
    configure_logging(settings.log_level)

    effective_target = target if target is not None else settings.arxiv_target_count
    effective_page_size = page_size if page_size is not None else settings.arxiv_page_size

    typer.echo(f"query    : {settings.arxiv_search_query}")
    typer.echo(f"target   : {effective_target} papers, {effective_page_size} per request")
    typer.echo(f"cache    : {settings.arxiv_raw_cache_dir}")
    typer.echo("")

    records: list[PaperRecord] = []
    parse_failures = 0
    try:
        with ArxivClient(settings, use_cache=not refresh) as client:
            for page in client.iter_pages(
                target_count=effective_target, page_size=effective_page_size, start=start
            ):
                try:
                    page_records = parse_feed(page.raw_xml)
                except ArxivParseError as exc:
                    # One unreadable page should not discard the pages that worked.
                    parse_failures += 1
                    typer.echo(f"  page at start={page.start} did not parse: {exc}", err=True)
                    continue
                records.extend(page_records)
                typer.echo(
                    f"  start={page.start:<6} parsed {len(page_records):>4} "
                    f"of {page.entry_count} entries  (running total {len(records)})"
                )
    except ArxivClientError as exc:
        # Everything fetched so far is already cached, so a resumed run re-reads
        # it from disk rather than from the API.
        typer.echo("", err=True)
        typer.echo(f"fetch failed: {exc}", err=True)
        if records:
            typer.echo(f"storing the {len(records)} papers fetched before the failure")
            _store(records)
        raise typer.Exit(code=1) from exc

    if parse_failures:
        typer.echo(f"\n{parse_failures} page(s) failed to parse", err=True)

    if not records:
        typer.echo("no papers fetched; nothing to store", err=True)
        raise typer.Exit(code=1)

    _store(records)


def _store(records: list[PaperRecord]) -> None:
    with session_scope() as session:
        stats = upsert_records(session, records)

    typer.echo("")
    width = max(len(label) for label, _ in stats.as_rows())
    for label, value in stats.as_rows():
        typer.echo(f"  {label:<{width}}  {value}")


@app.command()
def reset(
    yes: bool = typer.Option(
        False, "--yes", help="Required. Confirms the dataset will be deleted."
    ),
    include_cache: bool = typer.Option(
        False,
        "--include-cache",
        help="Also delete cached raw feed pages, forcing a full refetch next run.",
    ),
) -> None:
    """Wipe papers, authors, categories, links and embeddings.

    The raw page cache is kept by default: wiping the database is routine, and
    re-fetching a dozen pages from a rate-limited API to recover from it is not.
    """
    settings = get_settings()
    configure_logging(settings.log_level)

    if not yes:
        typer.echo("refusing to wipe the dataset without --yes", err=True)
        raise typer.Exit(code=1)

    with session_scope() as session:
        # One statement, so the tables are never briefly inconsistent with each
        # other. CASCADE covers the join tables and embeddings; RESTART IDENTITY
        # means a fresh import starts from id 1 rather than continuing upward.
        session.execute(
            text(
                "TRUNCATE papers, authors, categories, paper_authors, "
                "paper_categories, paper_embeddings RESTART IDENTITY CASCADE"
            )
        )
    typer.echo("dataset wiped")

    if include_cache:
        with ArxivClient(settings) as client:
            removed = client.cache.clear()
        typer.echo(f"cleared {removed} cached page(s)")
    else:
        typer.echo("raw page cache kept (use --include-cache to clear it too)")


@app.command()
def status() -> None:
    """Report what is currently stored."""
    settings = get_settings()
    configure_logging(settings.log_level)

    with session_scope() as session:
        papers = session.scalar(select(func.count()).select_from(Paper)) or 0
        authors = session.scalar(select(func.count()).select_from(Author)) or 0
        categories = session.scalar(select(func.count()).select_from(Category)) or 0
        # Embeddings that match their paper's current text and the configured
        # model: the same definition `reindex` uses to decide what is pending.
        embeddings = count_current(session, settings.embedding_model)
        earliest = session.scalar(select(func.min(Paper.published_at)))
        latest = session.scalar(select(func.max(Paper.published_at)))
        last_run = session.scalar(select(func.max(Paper.last_ingested_at)))

    rows = [
        ("papers", str(papers)),
        ("authors", str(authors)),
        ("categories", str(categories)),
        ("current embeddings", str(embeddings)),
        ("awaiting embedding", str(papers - embeddings)),
        ("published range", f"{_date(earliest)} .. {_date(latest)}"),
        ("last ingested at", _stamp(last_run)),
    ]

    cache_dir = settings.arxiv_raw_cache_dir
    cached = len(list(cache_dir.glob("*.xml"))) if cache_dir.exists() else 0
    rows.append(("cached pages", str(cached)))

    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        typer.echo(f"  {label:<{width}}  {value}")


def _date(value: datetime | None) -> str:
    return value.date().isoformat() if value else "-"


def _stamp(value: datetime | None) -> str:
    return value.isoformat(timespec="seconds") if value else "-"


@app.command()
def reindex(
    rebuild: bool = typer.Option(
        False, "--all", help="Re-embed every paper, not just those needing it."
    ),
    batch_size: int = typer.Option(64, min=1, max=512, help="Papers per embedding batch."),
) -> None:
    """Generate embeddings for papers that need them.

    Incremental by default: a paper is embedded when it has no vector, when its
    text has changed since the vector was made, or when the vector came from a
    different model. So re-running after an ingest touches only what moved.
    Each batch is committed as it completes, so an interrupted run resumes
    where it stopped.
    """
    settings = get_settings()
    configure_logging(settings.log_level)

    typer.echo(f"model : {settings.embedding_model}")
    typer.echo("")

    with session_scope() as session:
        stats = run_reindex(session, batch_size=batch_size, rebuild=rebuild)

    width = max(len(label) for label, _ in stats.as_rows())
    for label, value in stats.as_rows():
        typer.echo(f"  {label:<{width}}  {value}")


if __name__ == "__main__":
    app()
