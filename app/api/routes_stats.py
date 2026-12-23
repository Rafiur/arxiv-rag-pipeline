"""Aggregation endpoints for charting.

**Every number here is computed by Postgres.** Each handler builds a `GROUP BY`
and returns what comes back. Nothing pulls rows into Python to count them —
including the median, which uses `percentile_cont` rather than sorting a list in
memory — so the answers stay correct, and cheap, as the corpus outgrows RAM.

The indexes these rely on (`ix_paper_authors_author_id`,
`ix_paper_categories_category_id`, `ix_papers_published_at`) exist for exactly
this reason: the aggregations group on the *other* side of the join tables, which
a composite primary key leading with `paper_id` does not help.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import Float, Integer, cast, desc, func, select

from app.api.deps import SessionDep
from app.models import Author, Category, Paper, PaperAuthor, PaperCategory
from app.schemas import (
    AuthorCount,
    AuthorsPerPaperBucket,
    AuthorsPerPaperResponse,
    CategoryCount,
    PapersOverTimePoint,
)

router = APIRouter(prefix="/stats", tags=["stats"])

# Bounded so a caller cannot ask for an unbounded result set.
Limit = Annotated[int, Query(ge=1, le=100, description="How many rows to return.")]


def _utc_midnight(day: date) -> datetime:
    return datetime.combine(day, time.min, tzinfo=UTC)


@router.get("/papers-over-time", response_model=list[PapersOverTimePoint])
def papers_over_time(
    session: SessionDep,
    granularity: Annotated[
        Literal["month", "year"], Query(description="Bucket size for `date_trunc`.")
    ] = "month",
    category: Annotated[
        str | None, Query(description="Restrict to one category code, e.g. `cs.AI`.")
    ] = None,
    from_date: Annotated[
        date | None, Query(alias="from", description="Inclusive lower bound (UTC date).")
    ] = None,
    to_date: Annotated[
        date | None, Query(alias="to", description="Inclusive upper bound (UTC date).")
    ] = None,
    primary_only: Annotated[
        bool,
        Query(
            description=(
                "Count each paper only under its primary category. By default a paper "
                "is counted under every category it belongs to, so totals exceed the "
                "paper count."
            ),
        ),
    ] = False,
) -> list[PapersOverTimePoint]:
    """Paper counts per period per category.

    By default a paper belonging to `cs.LG` and `cs.AI` is counted under both, so
    the series sum to more than the number of papers. That is the honest reading
    of "papers by category" for a multi-category corpus — and it is why the join
    table exists. `primary_only=true` gives the partition that sums to the paper
    count instead.

    Buckets and date bounds are in **UTC**, stated in the query rather than
    inherited from the database session's `TimeZone`, so the same request returns
    the same buckets whatever server it reaches.
    """
    if from_date and to_date and from_date > to_date:
        raise HTTPException(
            status_code=422,
            detail="`from` must not be after `to`",
        )

    # `date_trunc` on a timestamptz truncates in the session's time zone, which
    # would move a paper published at 23:30 UTC on the 31st into the next month
    # for a session east of Greenwich. Converting to UTC first pins it.
    period = func.date_trunc(granularity, func.timezone("UTC", Paper.published_at)).label("period")
    paper_count = func.count(Paper.id).label("paper_count")

    query = (
        select(period, Category.code.label("category"), paper_count)
        .join(PaperCategory, PaperCategory.paper_id == Paper.id)
        .join(Category, Category.id == PaperCategory.category_id)
        .group_by(period, Category.code)
        .order_by(period, Category.code)
    )

    if primary_only:
        query = query.where(PaperCategory.is_primary.is_(True))
    if category:
        query = query.where(Category.code == category)
    # Both bounds compare the bare column against a constant, so the index on
    # `published_at` can serve them. Wrapping the column in `date(...)` to get an
    # inclusive upper bound would read more simply and force a full scan.
    if from_date:
        query = query.where(Paper.published_at >= _utc_midnight(from_date))
    if to_date:
        query = query.where(Paper.published_at < _utc_midnight(to_date + timedelta(days=1)))

    return [
        PapersOverTimePoint(period=row.period.date(), category=row.category, count=row.paper_count)
        for row in session.execute(query).all()
    ]


@router.get("/top-categories", response_model=list[CategoryCount])
def top_categories(session: SessionDep, limit: Limit = 10) -> list[CategoryCount]:
    """Categories by number of papers, most first."""
    count = func.count(PaperCategory.paper_id).label("paper_count")
    query = (
        select(Category.code, count)
        .join(PaperCategory, PaperCategory.category_id == Category.id)
        .group_by(Category.code)
        .order_by(desc(count), Category.code)
        .limit(limit)
    )
    return [
        CategoryCount(code=row.code, paper_count=row.paper_count)
        for row in session.execute(query).all()
    ]


@router.get("/top-authors", response_model=list[AuthorCount])
def top_authors(session: SessionDep, limit: Limit = 10) -> list[AuthorCount]:
    """Authors by number of papers, most first.

    Counts are only as good as author identity, which arXiv gives us as a display
    name and nothing else — see the README's known limitations.
    """
    count = func.count(PaperAuthor.paper_id).label("paper_count")
    query = (
        select(Author.full_name, count)
        .join(PaperAuthor, PaperAuthor.author_id == Author.id)
        .group_by(Author.id, Author.full_name)
        .order_by(desc(count), Author.full_name)
        .limit(limit)
    )
    return [
        AuthorCount(full_name=row.full_name, paper_count=row.paper_count)
        for row in session.execute(query).all()
    ]


@router.get("/authors-per-paper", response_model=AuthorsPerPaperResponse)
def authors_per_paper(session: SessionDep) -> AuthorsPerPaperResponse:
    """Average, median and full distribution of authors per paper.

    The median comes from `percentile_cont` rather than from sorting a list in
    Python: pulling every paper's author count into the process to take a median
    is exactly the work the database is there to do. Papers with no authors are
    included as zero rather than dropped.
    """
    # Per-paper author counts. LEFT JOIN so an author-less paper counts as 0
    # instead of vanishing and quietly raising the average.
    per_paper = (
        select(
            Paper.id.label("paper_id"),
            func.count(PaperAuthor.author_id).label("n"),
        )
        .outerjoin(PaperAuthor, PaperAuthor.paper_id == Paper.id)
        .group_by(Paper.id)
        .subquery()
    )

    summary = session.execute(
        select(
            cast(func.avg(per_paper.c.n), Float).label("average"),
            cast(func.percentile_cont(0.5).within_group(per_paper.c.n.asc()), Float).label(
                "median"
            ),
        )
    ).one()

    histogram = session.execute(
        select(
            cast(per_paper.c.n, Integer).label("author_count"),
            func.count().label("papers"),
        )
        .group_by(per_paper.c.n)
        .order_by(per_paper.c.n)
    ).all()

    return AuthorsPerPaperResponse(
        average=round(summary.average, 2) if summary.average is not None else None,
        median=summary.median,
        histogram=[
            AuthorsPerPaperBucket(author_count=row.author_count, papers=row.papers)
            for row in histogram
        ],
    )
