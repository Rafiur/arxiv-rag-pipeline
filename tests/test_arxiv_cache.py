"""Tests for the on-disk raw page cache.

The cache exists to make re-running ingestion free. Its failure mode — serving a
page that was fetched under a different query — would be silent and would corrupt
the dataset, so the manifest checks get most of the attention here.
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.arxiv.cache import MANIFEST_NAME, CacheKey, RawPageCache
from app.arxiv.client import ArxivClient, ArxivClientError

from .helpers import FakeClock, feed

KEY = CacheKey(
    search_query="cat:cs.AI OR cat:cs.LG",
    page_size=100,
    sort_by="lastUpdatedDate",
    sort_order="descending",
)


@pytest.fixture
def cache(tmp_path) -> RawPageCache:
    return RawPageCache(tmp_path / "raw", KEY)


# --- basic round trip -------------------------------------------------------


def test_read_returns_none_when_nothing_is_cached(cache):
    assert cache.read(0) is None


def test_written_pages_are_read_back(cache):
    cache.write(0, "<feed>page one</feed>")
    cache.write(100, "<feed>page two</feed>")

    assert cache.read(0) == "<feed>page one</feed>"
    assert cache.read(100) == "<feed>page two</feed>"
    assert cache.page_count() == 2


def test_pages_are_named_by_offset(cache):
    cache.write(300, "<feed/>")

    assert (cache.directory / "300.xml").exists()


def test_writing_leaves_no_partial_files_behind(cache):
    cache.write(0, "<feed/>")

    assert list(cache.directory.glob("*.partial")) == []


def test_an_empty_cached_page_is_ignored(cache):
    cache.write(0, "<feed/>")
    (cache.directory / "0.xml").write_text("   ", encoding="utf-8")

    assert cache.read(0) is None


def test_clear_removes_pages_and_manifest(cache):
    cache.write(0, "<feed/>")
    cache.write(100, "<feed/>")

    assert cache.clear() == 2
    assert cache.page_count() == 0
    assert not (cache.directory / MANIFEST_NAME).exists()


# --- the manifest: the part that prevents silent corruption -----------------


def test_writing_records_a_manifest(cache):
    cache.write(0, "<feed/>")

    stored = json.loads((cache.directory / MANIFEST_NAME).read_text(encoding="utf-8"))

    assert stored["search_query"] == KEY.search_query
    assert stored["page_size"] == KEY.page_size


def test_pages_from_a_different_query_are_discarded(tmp_path):
    """Serving cs.AI pages to a cs.CL run would corrupt the dataset invisibly."""
    directory = tmp_path / "raw"
    RawPageCache(directory, KEY).write(0, "<feed>ai papers</feed>")

    other = CacheKey(
        search_query="cat:cs.CL",
        page_size=100,
        sort_by="lastUpdatedDate",
        sort_order="descending",
    )

    assert RawPageCache(directory, other).read(0) is None


def test_pages_from_a_different_page_size_are_discarded(tmp_path):
    """A page fetched with max_results=5 must not answer a request for 100."""
    directory = tmp_path / "raw"
    RawPageCache(directory, KEY).write(0, "<feed>five entries</feed>")

    smaller = CacheKey(
        search_query=KEY.search_query,
        page_size=5,
        sort_by=KEY.sort_by,
        sort_order=KEY.sort_order,
    )

    assert RawPageCache(directory, smaller).read(0) is None


def test_pages_from_a_different_sort_order_are_discarded(tmp_path):
    directory = tmp_path / "raw"
    RawPageCache(directory, KEY).write(0, "<feed/>")

    ascending = CacheKey(
        search_query=KEY.search_query,
        page_size=KEY.page_size,
        sort_by="submittedDate",
        sort_order="ascending",
    )

    assert RawPageCache(directory, ascending).read(0) is None


def test_pages_without_a_manifest_are_discarded(tmp_path):
    """Pages of unknown provenance are worse than no pages."""
    directory = tmp_path / "raw"
    directory.mkdir(parents=True)
    (directory / "0.xml").write_text("<feed>who knows</feed>", encoding="utf-8")

    assert RawPageCache(directory, KEY).read(0) is None


def test_an_unreadable_manifest_is_treated_as_absent(tmp_path):
    directory = tmp_path / "raw"
    directory.mkdir(parents=True)
    (directory / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    (directory / "0.xml").write_text("<feed/>", encoding="utf-8")

    assert RawPageCache(directory, KEY).read(0) is None


def test_a_matching_manifest_keeps_the_pages(tmp_path):
    directory = tmp_path / "raw"
    RawPageCache(directory, KEY).write(0, "<feed>kept</feed>")

    assert RawPageCache(directory, KEY).read(0) == "<feed>kept</feed>"


# --- how the client uses it -------------------------------------------------


def build(settings, handler, *, use_cache=True) -> ArxivClient:
    clock = FakeClock()
    return ArxivClient(
        settings,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        use_cache=use_cache,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )


def test_a_second_run_costs_no_upstream_requests(settings):
    """The whole point of the cache."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        start = int(request.url.params["start"])
        return httpx.Response(200, text=feed(entries=10, total=30, start=start))

    first = list(build(settings, handler).iter_pages(target_count=30, page_size=10))
    after_first = calls["n"]
    second = list(build(settings, handler).iter_pages(target_count=30, page_size=10))

    assert after_first == 3
    assert calls["n"] == 3, "the second run should have hit the network zero times"
    assert [p.entry_count for p in first] == [p.entry_count for p in second]
    assert [p.total_results for p in first] == [p.total_results for p in second]


def test_refresh_bypasses_the_cache_but_still_updates_it(settings):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, text=feed(entries=5, total=5))

    build(settings, handler).fetch_page(start=0, max_results=5)
    assert calls["n"] == 1

    # --refresh: goes to the network even though a cached page exists...
    build(settings, handler, use_cache=False).fetch_page(start=0, max_results=5)
    assert calls["n"] == 2

    # ...and what it fetched is still cached for the next ordinary run.
    build(settings, handler).fetch_page(start=0, max_results=5)
    assert calls["n"] == 2


def test_failed_fetches_are_not_cached(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Rate exceeded.")

    client = build(settings, handler)
    with pytest.raises(ArxivClientError):
        client.fetch_page(start=0, max_results=10)

    assert client.cache.read(0) is None


def test_a_corrupt_cached_page_raises_rather_than_silently_refetching(settings):
    """A cached page that will not parse is a broken file, not a throttle."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=feed(entries=5, total=5))

    client = build(settings, handler)
    client.fetch_page(start=0, max_results=5)
    (client.cache.directory / "0.xml").write_text("<feed>unclosed", encoding="utf-8")

    with pytest.raises(ArxivClientError, match="not valid XML"):
        build(settings, handler).fetch_page(start=0, max_results=5)


def test_a_smaller_probe_run_does_not_poison_a_full_ingest(settings):
    """`probe --page-size 5` must not leave 5-entry pages that a 100-page run trusts.

    The manifest records the page size actually used, not the configured one, so a
    later run at a different size discards these rather than ingesting short pages.
    """
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        size = int(request.url.params["max_results"])
        return httpx.Response(200, text=feed(entries=size, total=1000))

    # A small probe run, as a developer would do to sanity-check connectivity.
    build(settings, handler).fetch_page(start=0, max_results=5)
    assert calls["n"] == 1

    # The real ingest asks for 100 at the same offset and must not be handed the 5.
    page = build(settings, handler).fetch_page(start=0, max_results=100)

    assert calls["n"] == 2, "the 5-entry page should not have satisfied a 100-entry request"
    assert page.entry_count == 100


def test_the_manifest_records_the_page_size_actually_used(settings):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=feed(entries=5, total=5))

    client = build(settings, handler)
    client.fetch_page(start=0, max_results=5)

    stored = json.loads((client.cache.directory / MANIFEST_NAME).read_text(encoding="utf-8"))

    assert stored["page_size"] == 5
