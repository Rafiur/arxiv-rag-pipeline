"""Integration tests for the aggregation API.

Driven through `TestClient` with the session dependency overridden onto the test
database, so the HTTP layer — status codes, query validation, response shapes — is
exercised rather than just the query functions.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.api.deps import session_dependency
from app.api.main import create_app
from app.arxiv.parser import PaperRecord, content_hash
from app.ingest.pipeline import upsert_records

pytestmark = pytest.mark.integration


@pytest.fixture
def client(db_session):
    """An app whose sessions are the test database's."""
    application = create_app()
    application.dependency_overrides[session_dependency] = lambda: db_session
    with TestClient(application) as test_client:
        yield test_client


def record(
    arxiv_id: str,
    *,
    published: datetime,
    authors: list[str],
    categories: list[str],
    primary: str | None = None,
    title: str = "A Title",
) -> PaperRecord:
    primary = primary or categories[0]
    return PaperRecord(
        arxiv_id=arxiv_id,
        version=1,
        title=title,
        abstract="An abstract.",
        primary_category=primary,
        categories=categories,
        authors=authors,
        published_at=published,
        updated_at=published,
        doi=None,
        journal_ref=None,
        comment=None,
        pdf_url=None,
        content_hash=content_hash(title, "An abstract."),
    )


def seed(session, records: list[PaperRecord]) -> None:
    upsert_records(session, records)
    session.commit()


JAN_2024 = datetime(2024, 1, 10, 12, 0, tzinfo=UTC)
FEB_2024 = datetime(2024, 2, 10, 12, 0, tzinfo=UTC)
JAN_2025 = datetime(2025, 1, 10, 12, 0, tzinfo=UTC)


# --- empty database ---------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/stats/papers-over-time",
        "/stats/top-categories",
        "/stats/top-authors",
        "/stats/authors-per-paper",
    ],
)
def test_endpoints_are_empty_not_broken_on_a_fresh_database(client, path):
    """A clean `docker compose up` must not 500 before anything is ingested."""
    response = client.get(path)

    assert response.status_code == 200


def test_authors_per_paper_on_an_empty_database(client):
    body = client.get("/stats/authors-per-paper").json()

    assert body == {"average": None, "median": None, "histogram": []}


# --- health -----------------------------------------------------------------


def test_health_reports_counts(client, db_session):
    seed(db_session, [record("2401.1", published=JAN_2024, authors=["A"], categories=["cs.LG"])])

    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["database"] == "up"
    assert body["papers"] == 1
    assert body["embedded"] == 0
    assert body["awaiting_embedding"] == 1
    assert body["embedding_model"]


def test_health_is_503_when_the_database_is_unreachable(db_session):
    """A 200 saying "down" is a health check that never fails."""
    from sqlalchemy.exc import OperationalError

    def broken():
        class Broken:
            def execute(self, *a, **k):
                raise OperationalError("SELECT 1", {}, Exception("no server"))

            def scalar(self, *a, **k):
                raise OperationalError("SELECT 1", {}, Exception("no server"))

        yield Broken()

    application = create_app()
    application.dependency_overrides[session_dependency] = broken
    with TestClient(application) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["database"] == "down"


# --- papers over time -------------------------------------------------------


def test_papers_over_time_buckets_by_month(client, db_session):
    seed(
        db_session,
        [
            record("2401.1", published=JAN_2024, authors=["A"], categories=["cs.LG"]),
            record("2401.2", published=JAN_2024, authors=["B"], categories=["cs.LG"]),
            record("2402.1", published=FEB_2024, authors=["C"], categories=["cs.LG"]),
        ],
    )

    body = client.get("/stats/papers-over-time?granularity=month").json()

    assert body == [
        {"period": "2024-01-01", "category": "cs.LG", "count": 2},
        {"period": "2024-02-01", "category": "cs.LG", "count": 1},
    ]


def test_papers_over_time_buckets_by_year(client, db_session):
    seed(
        db_session,
        [
            record("2401.1", published=JAN_2024, authors=["A"], categories=["cs.LG"]),
            record("2402.1", published=FEB_2024, authors=["B"], categories=["cs.LG"]),
            record("2501.1", published=JAN_2025, authors=["C"], categories=["cs.LG"]),
        ],
    )

    body = client.get("/stats/papers-over-time?granularity=year").json()

    assert body == [
        {"period": "2024-01-01", "category": "cs.LG", "count": 2},
        {"period": "2025-01-01", "category": "cs.LG", "count": 1},
    ]


def test_a_multi_category_paper_is_counted_under_each_category(client, db_session):
    """Documented behaviour: series sum to more than the paper count."""
    seed(
        db_session,
        [record("2401.1", published=JAN_2024, authors=["A"], categories=["cs.LG", "cs.AI"])],
    )

    body = client.get("/stats/papers-over-time").json()

    assert sorted(row["category"] for row in body) == ["cs.AI", "cs.LG"]
    assert sum(row["count"] for row in body) == 2


def test_primary_only_counts_each_paper_once(client, db_session):
    seed(
        db_session,
        [
            record(
                "2401.1",
                published=JAN_2024,
                authors=["A"],
                categories=["cs.LG", "cs.AI"],
                primary="cs.LG",
            )
        ],
    )

    body = client.get("/stats/papers-over-time?primary_only=true").json()

    assert body == [{"period": "2024-01-01", "category": "cs.LG", "count": 1}]


def test_papers_over_time_filters_by_category(client, db_session):
    seed(
        db_session,
        [
            record("2401.1", published=JAN_2024, authors=["A"], categories=["cs.LG"]),
            record("2401.2", published=JAN_2024, authors=["B"], categories=["cs.CL"]),
        ],
    )

    body = client.get("/stats/papers-over-time?category=cs.CL").json()

    assert body == [{"period": "2024-01-01", "category": "cs.CL", "count": 1}]


def test_date_bounds_are_inclusive(client, db_session):
    seed(
        db_session,
        [
            record("2401.1", published=JAN_2024, authors=["A"], categories=["cs.LG"]),
            record("2402.1", published=FEB_2024, authors=["B"], categories=["cs.LG"]),
        ],
    )

    # `to` is the same day as the January paper, which is stored at 12:00 — a naive
    # `published_at <= date` comparison would drop it.
    body = client.get("/stats/papers-over-time?from=2024-01-10&to=2024-01-10").json()

    assert body == [{"period": "2024-01-01", "category": "cs.LG", "count": 1}]


def test_a_reversed_date_range_is_rejected(client):
    """An empty result would read as "no papers"; the request is simply wrong."""
    response = client.get("/stats/papers-over-time?from=2024-02-01&to=2024-01-01")

    assert response.status_code == 422
    assert "from" in response.json()["detail"]


@pytest.mark.parametrize("zone", ["UTC", "Asia/Dhaka", "America/Los_Angeles"])
def test_buckets_and_bounds_are_utc_whatever_the_session_time_zone(client, db_session, zone):
    """`date_trunc` on a timestamptz follows the session's TimeZone unless told
    otherwise. A paper published at 23:30 UTC on 31 January belongs to January —
    not to February for a server configured east of Greenwich."""
    late_january = datetime(2024, 1, 31, 23, 30, tzinfo=UTC)
    early_february = datetime(2024, 2, 1, 0, 30, tzinfo=UTC)
    seed(
        db_session,
        [
            record("2401.1", published=late_january, authors=["A"], categories=["cs.LG"]),
            record("2402.1", published=early_february, authors=["B"], categories=["cs.LG"]),
        ],
    )
    db_session.execute(text(f"SET TIME ZONE '{zone}'"))

    buckets = client.get("/stats/papers-over-time").json()
    january_only = client.get("/stats/papers-over-time?to=2024-01-31").json()
    february_only = client.get("/stats/papers-over-time?from=2024-02-01").json()

    assert buckets == [
        {"period": "2024-01-01", "category": "cs.LG", "count": 1},
        {"period": "2024-02-01", "category": "cs.LG", "count": 1},
    ]
    assert january_only == buckets[:1]
    assert february_only == buckets[1:]


def test_an_invalid_granularity_is_rejected_not_crashed(client):
    response = client.get("/stats/papers-over-time?granularity=fortnight")

    assert response.status_code == 422


# --- top categories and authors ---------------------------------------------


def test_top_categories_orders_by_count(client, db_session):
    seed(
        db_session,
        [
            record("2401.1", published=JAN_2024, authors=["A"], categories=["cs.LG"]),
            record("2401.2", published=JAN_2024, authors=["B"], categories=["cs.LG"]),
            record("2401.3", published=JAN_2024, authors=["C"], categories=["cs.LG", "cs.AI"]),
        ],
    )

    body = client.get("/stats/top-categories").json()

    assert body == [
        {"code": "cs.LG", "paper_count": 3},
        {"code": "cs.AI", "paper_count": 1},
    ]


def test_top_categories_honours_limit(client, db_session):
    seed(
        db_session,
        [
            record("2401.1", published=JAN_2024, authors=["A"], categories=["cs.LG"]),
            record("2401.2", published=JAN_2024, authors=["B"], categories=["cs.AI"]),
            record("2401.3", published=JAN_2024, authors=["C"], categories=["cs.CL"]),
        ],
    )

    assert len(client.get("/stats/top-categories?limit=2").json()) == 2


def test_limit_is_bounded(client):
    """An unbounded limit is an invitation to scan the table."""
    assert client.get("/stats/top-categories?limit=0").status_code == 422
    assert client.get("/stats/top-categories?limit=1000").status_code == 422


def test_top_authors_counts_papers_per_author(client, db_session):
    seed(
        db_session,
        [
            record("2401.1", published=JAN_2024, authors=["Ada", "Grace"], categories=["cs.LG"]),
            record("2401.2", published=JAN_2024, authors=["Ada"], categories=["cs.LG"]),
            record("2401.3", published=JAN_2024, authors=["Ada", "Grace"], categories=["cs.LG"]),
        ],
    )

    body = client.get("/stats/top-authors").json()

    assert body == [
        {"full_name": "Ada", "paper_count": 3},
        {"full_name": "Grace", "paper_count": 2},
    ]


def test_top_authors_uses_normalised_identity(client, db_session):
    """`Y. LeCun` and `Y.  LeCun` are one author, so one count of 2."""
    seed(
        db_session,
        [
            record("2401.1", published=JAN_2024, authors=["Y. LeCun"], categories=["cs.LG"]),
            record("2401.2", published=JAN_2024, authors=["Y.  LeCun"], categories=["cs.LG"]),
        ],
    )

    body = client.get("/stats/top-authors").json()

    assert len(body) == 1
    assert body[0]["paper_count"] == 2


# --- authors per paper ------------------------------------------------------


def test_authors_per_paper_median_with_an_odd_number_of_papers(client, db_session):
    seed(
        db_session,
        [
            record("2401.1", published=JAN_2024, authors=["A"], categories=["cs.LG"]),
            record("2401.2", published=JAN_2024, authors=["A", "B"], categories=["cs.LG"]),
            record("2401.3", published=JAN_2024, authors=["A", "B", "C"], categories=["cs.LG"]),
        ],
    )

    body = client.get("/stats/authors-per-paper").json()

    assert body["average"] == 2.0
    assert body["median"] == 2.0


def test_authors_per_paper_median_with_an_even_number_of_papers(client, db_session):
    """`percentile_cont` interpolates, so four papers of 1/2/3/4 give 2.5."""
    seed(
        db_session,
        [
            record("2401.1", published=JAN_2024, authors=["A"], categories=["cs.LG"]),
            record("2401.2", published=JAN_2024, authors=["A", "B"], categories=["cs.LG"]),
            record("2401.3", published=JAN_2024, authors=["A", "B", "C"], categories=["cs.LG"]),
            record(
                "2401.4", published=JAN_2024, authors=["A", "B", "C", "D"], categories=["cs.LG"]
            ),
        ],
    )

    body = client.get("/stats/authors-per-paper").json()

    assert body["median"] == 2.5
    assert body["average"] == 2.5


def test_authors_per_paper_histogram_sums_to_the_paper_count(client, db_session):
    seed(
        db_session,
        [
            record("2401.1", published=JAN_2024, authors=["A"], categories=["cs.LG"]),
            record("2401.2", published=JAN_2024, authors=["A", "B"], categories=["cs.LG"]),
            record("2401.3", published=JAN_2024, authors=["C", "D"], categories=["cs.LG"]),
        ],
    )

    body = client.get("/stats/authors-per-paper").json()

    assert body["histogram"] == [
        {"author_count": 1, "papers": 1},
        {"author_count": 2, "papers": 2},
    ]
    assert sum(bucket["papers"] for bucket in body["histogram"]) == 3


def test_a_paper_with_no_authors_counts_as_zero_not_missing(client, db_session):
    """Dropping author-less papers would quietly inflate the average."""
    seed(
        db_session,
        [
            record("2401.1", published=JAN_2024, authors=[], categories=["cs.LG"]),
            record("2401.2", published=JAN_2024, authors=["A", "B"], categories=["cs.LG"]),
        ],
    )

    body = client.get("/stats/authors-per-paper").json()

    assert body["average"] == 1.0
    assert {"author_count": 0, "papers": 1} in body["histogram"]
