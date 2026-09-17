"""Aggregation endpoints for charting.

**Every number here is computed by Postgres.** The brief is explicit that these
must come from the database rather than being recomputed from the arXiv feed, so
each handler builds a `GROUP BY` and returns what comes back. Nothing pulls rows
into Python to count them — including the median, which uses `percentile_cont`
rather than sorting a list in memory.

The indexes these rely on (`ix_paper_authors_author_id`,
`ix_paper_categories_category_id`, `ix_papers_published_at`) were added in the
first migration for exactly this reason: the aggregations group on the *other*
side of the join tables, which a composite primary key leading with `paper_id`
does not help.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from fastapi import APIRouter, Query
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


@router.get("/papers-over-time", response_model=list[PapersOverTimePoint])
def papers_over_time(
    session: SessionDep,
    granularity: Literal["month", "year"] = Query(
        "month", description="Bucket size for `date_trunc`."
    ),
    category: str | None = Query(None, description="Restrict to one category code, e.g. `cs.AI`."),
    from_date: date | None = Query(None, alias="from", description="Inclusive lower bound."),
    to_date: date | None = Query(None, alias="to", description="Inclusive upper bound."),
    primary_only: bool = Query(
        False,
        description=(
            "Count each paper only under its primary category. By default a paper "
            "is counted under every category it belongs to, so totals exceed the "
            "paper count."
        ),
    ),
) -> list[PapersOverTimePoint]:
    """Paper counts per period per category.

    By default a paper belonging to `cs.LG` and `cs.AI` is counted under both, so
    the series sum to more than the number of papers. That is the honest reading
    of "papers by category" for a multi-category corpus — and it is why the join
    table exists. `primary_only=true` gives the partition that sums to the paper
    count instead.
    """
    period = func.date_trunc(granularity, Paper.published_at).label("period")

    query = (
        select(period, Category.code.label("category"), func.count(Paper.id).label("count"))
        .join(PaperCategory, PaperCategory.paper_id == Paper.id)
        .join(Category, Category.id == PaperCategory.category_id)
        .group_by(period, Category.code)
        .order_by(period, Category.code)
    )

    if primary_only:
        query = query.where(PaperCategory.is_primary.is_(True))
    if category:
        query = query.where(Category.code == category)
    if from_date:
        query = query.where(Paper.published_at >= from_date)
    if to_date:
        # Inclusive upper bound: `published_at` is a timestamp, so `<= to_date`
        # would drop everything published later the same day.
        query = query.where(func.date(Paper.published_at) <= to_date)

    return [
        PapersOverTimePoint(period=row.period.date(), category=row.category, count=row.count)
        for row in session.execute(query).all()
    ]


@router.get("/top-categories", response_model=list[CategoryCount])
def top_categories(
    session: SessionDep,
    limit: int = Query(10, ge=1, le=100, description="Bounded so a caller cannot ask for a scan."),
) -> list[CategoryCount]:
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
def top_authors(
    session: SessionDep,
    limit: int = Query(10, ge=1, le=100),
) -> list[AuthorCount]:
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
    Python — pulling every paper's author count into the process to take a median
    is precisely the "recomputed outside the database" thing the brief rules out.
    Papers with no authors are included as zero rather than dropped.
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
            cast(
                func.percentile_cont(0.5).within_group(per_paper.c.n.asc()), Float
            ).label("median"),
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
