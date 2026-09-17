"""Unit tests for the arXiv transport layer. No network, no real sleeping.

`httpx.MockTransport` drives the client with canned responses, and the clock is
injected so throttle and backoff can be asserted rather than waited out.
"""

from __future__ import annotations

import httpx
import pytest

from app.arxiv.client import ArxivClient, ArxivClientError, RateLimiter

from .helpers import FakeClock, feed


def build_client(settings, handler, clock: FakeClock | None = None) -> ArxivClient:
    clock = clock or FakeClock()
    return ArxivClient(
        settings,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )


# --- rate limiting --------------------------------------------------------


def test_rate_limiter_does_not_sleep_on_first_call():
    clock = FakeClock()
    limiter = RateLimiter(3.0, sleep=clock.sleep, monotonic=clock.monotonic)

    limiter.wait()

    assert clock.slept == []


def test_rate_limiter_sleeps_the_remaining_interval():
    clock = FakeClock()
    limiter = RateLimiter(3.0, sleep=clock.sleep, monotonic=clock.monotonic)

    limiter.wait()
    clock.now += 1.0  # only a third of the interval has passed
    limiter.wait()

    assert clock.slept == pytest.approx([2.0])


def test_rate_limiter_does_not_sleep_once_the_interval_has_elapsed():
    clock = FakeClock()
    limiter = RateLimiter(3.0, sleep=clock.sleep, monotonic=clock.monotonic)

    limiter.wait()
    clock.now += 5.0
    limiter.wait()

    assert clock.slept == []


def test_consecutive_requests_are_spaced_by_the_interval(settings):
    clock = FakeClock()
    client = build_client(
        settings,
        lambda request: httpx.Response(200, text=feed(entries=1, total=10)),
        clock,
    )

    client.fetch_page(start=0, max_results=1)
    client.fetch_page(start=1, max_results=1)

    assert clock.slept == pytest.approx([3.0])


# --- request shape --------------------------------------------------------


def test_request_carries_a_descriptive_user_agent(settings):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=feed(entries=1))

    build_client(settings, handler).fetch_page(start=0, max_results=1)

    assert "arxiv-rag-pipeline" in seen[0].headers["user-agent"]


def test_user_agent_includes_the_contact_email_when_configured(settings):
    settings.arxiv_contact_email = "someone@example.com"
    client = build_client(settings, lambda r: httpx.Response(200, text=feed(entries=1)))

    assert "mailto:someone@example.com" in client.user_agent


def test_query_params_cover_every_category_and_sort_by_last_updated(settings):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, text=feed(entries=1))

    build_client(settings, handler).fetch_page(start=7, max_results=25)

    params = seen[0].url.params
    assert params["search_query"] == "cat:cs.AI OR cat:cs.LG"
    assert params["start"] == "7"
    assert params["max_results"] == "25"
    # Revised papers must resurface, not only newly submitted ones.
    assert params["sortBy"] == "lastUpdatedDate"
    assert params["sortOrder"] == "descending"


# --- retries --------------------------------------------------------------


def test_empty_feed_is_retried_then_reported_as_end_of_results(settings):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, text=feed(entries=0, total=0))

    page = build_client(settings, handler).fetch_page(start=0, max_results=10)

    assert calls["n"] == 3  # arxiv_max_retries
    assert page.is_empty  # end of results, not an exception


def test_empty_feed_that_recovers_is_returned(settings):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, text=feed(entries=0, total=0))
        return httpx.Response(200, text=feed(entries=5, total=5))

    page = build_client(settings, handler).fetch_page(start=0, max_results=10)

    assert calls["n"] == 2
    assert page.entry_count == 5


def test_non_xml_body_with_a_200_is_retried(settings):
    """arXiv signals throttling with 'Rate exceeded.' in the body and status 200."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(200, text="Rate exceeded.")
        return httpx.Response(200, text=feed(entries=3, total=3))

    page = build_client(settings, handler).fetch_page(start=0, max_results=10)

    assert calls["n"] == 2
    assert page.entry_count == 3


def test_server_error_is_retried(settings):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(200, text=feed(entries=2, total=2))

    page = build_client(settings, handler).fetch_page(start=0, max_results=10)

    assert calls["n"] == 3
    assert page.entry_count == 2


def test_persistent_server_error_raises(settings):
    client = build_client(settings, lambda r: httpx.Response(500, text="boom"))

    with pytest.raises(ArxivClientError, match="after 3 attempts"):
        client.fetch_page(start=0, max_results=10)


def test_client_error_is_not_retried(settings):
    """A 4xx means we built a bad request; repeating it changes nothing."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, text="bad request")

    with pytest.raises(ArxivClientError, match="http 400"):
        build_client(settings, handler).fetch_page(start=0, max_results=10)

    assert calls["n"] == 1


def test_transport_error_is_retried(settings):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, text=feed(entries=1, total=1))

    page = build_client(settings, handler).fetch_page(start=0, max_results=10)

    assert calls["n"] == 2
    assert page.entry_count == 1


def test_backoff_grows_between_attempts(settings):
    clock = FakeClock()
    client = build_client(settings, lambda r: httpx.Response(500), clock)

    with pytest.raises(ArxivClientError):
        client.fetch_page(start=0, max_results=10)

    # Two backoff sleeps, none after the final attempt.
    assert 2.0 in clock.slept
    assert 4.0 in clock.slept


def test_throttling_backs_off_far_longer_than_a_server_error(settings):
    """arXiv's rate-limit penalty outlasts a 2s/4s exponential backoff."""
    clock = FakeClock()
    client = build_client(settings, lambda r: httpx.Response(429, text="Rate exceeded."), clock)

    with pytest.raises(ArxivClientError):
        client.fetch_page(start=0, max_results=10)

    assert max(clock.slept) >= 30.0


def test_retry_after_header_is_honoured(settings):
    clock = FakeClock()
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "7"}, text="slow down")
        return httpx.Response(200, text=feed(entries=1, total=1))

    page = build_client(settings, handler, clock).fetch_page(start=0, max_results=10)

    assert page.entry_count == 1
    assert 7.0 in clock.slept


def test_unparseable_retry_after_falls_back_to_the_throttle_floor(settings):
    """arXiv does not send the HTTP-date form, but ignoring it beats guessing at it."""
    clock = FakeClock()
    client = build_client(
        settings,
        lambda r: httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}),
        clock,
    )

    with pytest.raises(ArxivClientError):
        client.fetch_page(start=0, max_results=10)

    assert max(clock.slept) >= 30.0


def test_non_xml_body_also_backs_off_as_throttling(settings):
    clock = FakeClock()
    client = build_client(settings, lambda r: httpx.Response(200, text="Rate exceeded."), clock)

    with pytest.raises(ArxivClientError):
        client.fetch_page(start=0, max_results=10)

    assert max(clock.slept) >= 30.0


# --- pagination -----------------------------------------------------------


def test_iter_pages_stops_at_the_target_count(settings):
    seen: list[httpx.QueryParams] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.params)
        start = int(request.url.params["start"])
        return httpx.Response(200, text=feed(entries=10, total=1000, start=start))

    pages = list(build_client(settings, handler).iter_pages(target_count=25, page_size=10))

    assert [p.entry_count for p in pages] == [10, 10, 10]
    assert [p["start"] for p in seen] == ["0", "10", "20"]
    # The final request asks only for what is still missing, not a whole page.
    assert [p["max_results"] for p in seen] == ["10", "10", "5"]


def test_iter_pages_stops_when_the_result_set_is_exhausted(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        start = int(request.url.params["start"])
        remaining = max(0, 25 - start)
        return httpx.Response(200, text=feed(entries=min(10, remaining), total=25, start=start))

    pages = list(build_client(settings, handler).iter_pages(target_count=1000, page_size=10))

    assert sum(p.entry_count for p in pages) == 25


def test_iter_pages_advances_by_entries_actually_returned(settings):
    """arXiv sometimes returns fewer entries than requested; start must not skip them."""
    starts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        start = int(request.url.params["start"])
        starts.append(request.url.params["start"])
        return httpx.Response(200, text=feed(entries=4, total=1000, start=start))

    list(build_client(settings, handler).iter_pages(target_count=12, page_size=10))

    assert starts == ["0", "4", "8"]


def test_iter_pages_terminates_on_an_empty_feed(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        start = int(request.url.params["start"])
        if start >= 10:
            return httpx.Response(200, text=feed(entries=0, total=1000))
        return httpx.Response(200, text=feed(entries=10, total=1000, start=start))

    pages = list(build_client(settings, handler).iter_pages(target_count=1000, page_size=10))

    assert len(pages) == 1


# --- partial-dataset safety ------------------------------------------------
#
# The dangerous failure for this client is not crashing: it is stopping
# pagination early and reporting a partial dataset as a complete one. Nothing
# downstream can tell the difference, so these get their own section.


def test_throttled_then_empty_feed_raises_instead_of_truncating(settings):
    """A 429 followed by an empty feed must not read as end-of-results.

    arXiv hands back empty feeds under load, so this exact sequence is realistic.
    Treating the final empty attempt as "no more results" would silently ingest
    one page of a thousand-paper dataset and report success.
    """
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(429, text="Rate exceeded.")
        return httpx.Response(200, text=feed(entries=0, total=1000))

    with pytest.raises(ArxivClientError, match="after 3 attempts"):
        build_client(settings, handler).fetch_page(start=10, max_results=10)


def test_iter_pages_raises_rather_than_returning_a_short_dataset(settings):
    """The whole point: a mid-run throttle must not look like a finished run."""

    def handler(request: httpx.Request) -> httpx.Response:
        start = int(request.url.params["start"])
        if start == 0:
            return httpx.Response(200, text=feed(entries=10, total=1000))
        if handler.calls < 2:  # type: ignore[attr-defined]
            handler.calls += 1  # type: ignore[attr-defined]
            return httpx.Response(429, text="Rate exceeded.")
        return httpx.Response(200, text=feed(entries=0, total=1000))

    handler.calls = 0  # type: ignore[attr-defined]

    with pytest.raises(ArxivClientError):
        list(build_client(settings, handler).iter_pages(target_count=1000, page_size=10))


def test_failure_reports_the_offset_so_the_run_can_be_resumed(settings):
    client = build_client(settings, lambda r: httpx.Response(500, text="boom"))

    with pytest.raises(ArxivClientError) as caught:
        client.fetch_page(start=700, max_results=100)

    assert caught.value.start == 700
    assert "start=700" in str(caught.value)


def test_only_an_unambiguous_empty_feed_ends_pagination(settings):
    """Every attempt empty is genuinely end-of-results, and still returns a page."""
    page = build_client(
        settings, lambda r: httpx.Response(200, text=feed(entries=0, total=0))
    ).fetch_page(start=0, max_results=10)

    assert page.is_empty


# --- throttle backoff ------------------------------------------------------


def test_throttle_backoff_doubles_from_the_configured_base(settings):
    clock = FakeClock()
    client = build_client(settings, lambda r: httpx.Response(429, text="Rate exceeded."), clock)

    with pytest.raises(ArxivClientError):
        client.fetch_page(start=0, max_results=10)

    # base 30 -> 30s then 60s; no sleep after the final attempt.
    backoffs = [s for s in clock.slept if s >= 30.0]
    assert backoffs == pytest.approx([30.0, 60.0])


def test_server_errors_use_the_shorter_ladder_not_the_throttle_base(settings):
    """A 5xx is usually transient; waiting 30s on it wastes a minute for nothing."""
    clock = FakeClock()
    client = build_client(settings, lambda r: httpx.Response(503), clock)

    with pytest.raises(ArxivClientError):
        client.fetch_page(start=0, max_results=10)

    assert max(clock.slept) < 30.0
