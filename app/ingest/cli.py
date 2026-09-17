"""Command line entry point for ingestion.

Only `probe` exists at this stage: it exercises the arXiv client against the live
API and saves the raw feed, which is also how the parser test fixture is produced.
`ingest`, `reset` and `status` arrive with the storage layer.
"""

from __future__ import annotations

import logging
from pathlib import Path

import typer

from app.arxiv.client import ArxivClient, ArxivClientError
from app.config import get_settings
from app.logging_conf import configure_logging

logger = logging.getLogger(__name__)

app = typer.Typer(
    add_completion=False,
    help="Ingest arXiv papers into Postgres.",
)


@app.callback()
def main() -> None:
    """Keeps subcommands addressable by name even while only one exists."""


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


if __name__ == "__main__":
    app()
