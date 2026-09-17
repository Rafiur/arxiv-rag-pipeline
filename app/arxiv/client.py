"""HTTP client for the arXiv Atom API.

Responsibilities stop at *transport*: throttling, retries and pagination control.
Turning a feed into records is `app/arxiv/parser.py`'s job, so this module only
peeks at the XML far enough to answer two questions — how many entries came back,
and how many exist in total — and hands the raw document on untouched.

Four behaviours here matter, and all four were learned the hard way against the
live API rather than read out of the docs:

* **Throttle.** arXiv documents one request per 3 seconds; this client spaces them
  at 5, because the API has been returning 429s to clients honouring 3. A
  monotonic-clock limiter sleeps the remainder before every request, retries
  included. One request in flight at a time — no threads, no concurrency.
* **Retries.** The API intermittently returns an empty `<feed>` with a 200. It also
  signals throttling with a 200 whose body is the plain text ``Rate exceeded.``
  rather than an error status, so "did this parse as XML" is part of the success
  check, not just the status code. Throttle responses back off from 30s and double.
* **Empty is end-of-results only when it is unambiguous.** A feed still empty after
  every attempt terminates pagination. But if *any* attempt in that sequence was
  throttled or errored, it raises instead — returning an empty page there would
  stop pagination early and report a partial dataset as a complete one, which is
  much worse than crashing, because nothing looks wrong afterwards.
* **Pages are cached to disk** (`app/arxiv/cache.py`). The full dataset is about
  twelve requests; every re-run after that costs nothing upstream.

Requests are always GET. POST bypasses arXiv's Fastly cache and reaches the origin
every time, which draws 429s far sooner.
"""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import httpx

from app import __version__
from app.arxiv.cache import CacheKey, RawPageCache
from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

ATOM_NS = "http://www.w3.org/2005/Atom"
OPENSEARCH_NS = "http://a9.com/-/spec/opensearch/1.1/"

_ENTRY_TAG = f"{{{ATOM_NS}}}entry"
_TOTAL_RESULTS_TAG = f"{{{OPENSEARCH_NS}}}totalResults"

# Statuses worth trying again. Everything else in the 4xx range is our bug, not theirs.
_RETRYABLE_STATUSES = frozenset({429})

# `lastUpdatedDate` surfaces newly *revised* papers alongside newly submitted ones,
# which is what "support updating the dataset" actually needs. Part of the cache key,
# since pages fetched under a different ordering are a different result set.
SORT_BY = "lastUpdatedDate"
SORT_ORDER = "descending"


class ArxivClientError(RuntimeError):
    """The arXiv API could not be read successfully.

    Carries the offset the run died on, so a caller can resume from there rather
    than starting the whole dataset again.
    """

    def __init__(self, message: str, *, start: int | None = None) -> None:
        super().__init__(message)
        self.start = start


class _RetryableResponse(Exception):
    """Internal: this attempt failed in a way that is worth repeating."""

    def __init__(
        self,
        reason: str,
        *,
        empty_feed: bool = False,
        throttled: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(reason)
        self.empty_feed = empty_feed
        self.throttled = throttled
        self.retry_after = retry_after

    def backoff_seconds(self, attempt: int, throttle_base: float) -> float:
        """How long to wait before the next attempt.

        Throttling and server errors get different curves. Once arXiv decides you
        are over budget it stays annoyed for minutes, so a 429 backs off from
        `throttle_base` and doubles — 30s, 60s, 120s, 240s. A 5xx or a dropped
        connection is usually transient and gets the shorter 2s, 4s, 8s ladder.
        """
        if self.retry_after is not None:
            return self.retry_after
        if self.throttled:
            return throttle_base * (2.0 ** (attempt - 1))
        return 2.0**attempt


@dataclass(frozen=True)
class FeedPage:
    """One page of results.

    `raw_xml` is the untouched response body — session 2's parser consumes it.
    The rest is pagination bookkeeping.
    """

    raw_xml: str
    total_results: int
    entry_count: int
    start: int

    @property
    def is_empty(self) -> bool:
        return self.entry_count == 0


class RateLimiter:
    """Allow at most one call per `min_interval` seconds, on the monotonic clock.

    The monotonic clock matters: the wall clock can jump backwards (NTP, DST) and
    would then let a burst through.
    """

    def __init__(
        self,
        min_interval: float,
        *,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._min_interval = min_interval
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_call_at: float | None = None

    def wait(self) -> None:
        now = self._monotonic()
        if self._last_call_at is not None:
            remaining = self._min_interval - (now - self._last_call_at)
            if remaining > 0:
                logger.debug("throttling for %.2fs", remaining)
                self._sleep(remaining)
                now = self._monotonic()
        self._last_call_at = now


class ArxivClient:
    """Paginating, throttled reader for `export.arxiv.org/api/query`."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: httpx.Client | None = None,
        cache: RawPageCache | None = None,
        use_cache: bool = True,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings or get_settings()
        self._sleep = sleep
        self._cache = cache if cache is not None else self._build_cache()
        # `--refresh` sets use_cache=False: skip *reading* the cache and go to the
        # network, but still write what comes back, so the next run benefits.
        self._read_cache = use_cache
        self._limiter = RateLimiter(
            self._settings.arxiv_min_request_interval,
            sleep=sleep,
            monotonic=monotonic,
        )
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=self._settings.arxiv_timeout,
            follow_redirects=True,
        )

    def _build_cache(self) -> RawPageCache | None:
        directory = self._settings.arxiv_raw_cache_dir
        if directory is None:
            return None
        return RawPageCache(
            directory,
            CacheKey(
                search_query=self._settings.arxiv_search_query,
                page_size=self._settings.arxiv_page_size,
                sort_by=SORT_BY,
                sort_order=SORT_ORDER,
            ),
        )

    @property
    def cache(self) -> RawPageCache | None:
        return self._cache

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> ArxivClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- request building --------------------------------------------------

    @property
    def user_agent(self) -> str:
        """arXiv asks for a descriptive User-Agent, and a contact address if you have one."""
        base = f"arxiv-rag-pipeline/{__version__} (+https://github.com/arxiv-rag-pipeline)"
        email = self._settings.arxiv_contact_email
        return f"{base}; mailto:{email}" if email else base

    def _params(self, start: int, max_results: int) -> dict[str, str | int]:
        return {
            "search_query": self._settings.arxiv_search_query,
            "start": start,
            "max_results": max_results,
            "sortBy": SORT_BY,
            "sortOrder": SORT_ORDER,
        }

    # -- fetching ----------------------------------------------------------

    def fetch_page(self, start: int, max_results: int) -> FeedPage:
        """Return one page, from cache when possible, otherwise from the API.

        End-of-results is reported as an empty page, and **only** when every
        attempt came back as an empty feed. If any attempt was throttled or
        errored, that is a failure and it raises — because returning an empty
        page there would stop pagination early and report a partial dataset as a
        complete one, which is a far worse outcome than a loud crash.
        """
        if self._cache is not None and self._read_cache:
            cached = self._cache.read(start, page_size=max_results)
            if cached is not None:
                return _page_from_xml(cached, start)

        attempts = self._settings.arxiv_max_retries
        throttle_base = self._settings.arxiv_backoff_base_seconds
        last_reason = "no attempts made"
        # Stays true only while every failure is an empty feed.
        only_empty_feeds = True

        for attempt in range(1, attempts + 1):
            self._limiter.wait()
            try:
                page = self._attempt(start, max_results)
            except _RetryableResponse as exc:
                last_reason = str(exc)
                only_empty_feeds = only_empty_feeds and exc.empty_feed
                logger.warning(
                    "arxiv fetch attempt %d/%d failed (start=%d): %s",
                    attempt,
                    attempts,
                    start,
                    last_reason,
                )
                if attempt < attempts:
                    # Backoff on top of the throttle; the limiter still applies
                    # its own interval before the next request goes out.
                    self._sleep(exc.backoff_seconds(attempt, throttle_base))
                continue

            if self._cache is not None:
                self._cache.write(start, page.raw_xml, page_size=max_results)
            return page

        if only_empty_feeds:
            logger.info(
                "empty feed after %d attempts at start=%d; treating as end of results",
                attempts,
                start,
            )
            return FeedPage(raw_xml="", total_results=0, entry_count=0, start=start)

        raise ArxivClientError(
            f"arXiv request failed after {attempts} attempts (start={start}): {last_reason}. "
            f"Resume from start={start} once the API recovers.",
            start=start,
        )

    def _attempt(self, start: int, max_results: int) -> FeedPage:
        try:
            response = self._client.get(
                self._settings.arxiv_api_url,
                params=self._params(start, max_results),
                headers={"User-Agent": self.user_agent},
            )
        except httpx.TransportError as exc:
            raise _RetryableResponse(f"transport error: {exc}") from exc

        status = response.status_code
        if status in _RETRYABLE_STATUSES:
            raise _RetryableResponse(
                f"http {status}",
                throttled=True,
                retry_after=_read_retry_after(response),
            )
        if status >= 500:
            raise _RetryableResponse(f"http {status}")
        if status >= 400:
            # A 4xx means we built a bad request. Repeating it changes nothing.
            raise ArxivClientError(f"arXiv returned http {status} for start={start}")

        # A 200 is not yet a success: throttling arrives as `Rate exceeded.` in the body.
        try:
            root = ET.fromstring(response.text)
        except ET.ParseError as exc:
            # `Rate exceeded.` arrives here: a 200 carrying a plain-text complaint.
            # Treat any non-XML body as a throttle signal and back off accordingly.
            snippet = response.text.strip()[:80]
            raise _RetryableResponse(
                f"body is not xml ({snippet!r}): {exc}", throttled=True
            ) from exc

        entry_count = len(root.findall(_ENTRY_TAG))
        if entry_count == 0:
            raise _RetryableResponse("feed contained no entries", empty_feed=True)

        return FeedPage(
            raw_xml=response.text,
            total_results=_read_total_results(root),
            entry_count=entry_count,
            start=start,
        )

    def warm_cache(
        self,
        target_count: int | None = None,
        page_size: int | None = None,
        start: int = 0,
    ) -> int:
        """Fetch and cache every page for the configured query. Returns entries seen.

        The point of the cache: pay the upstream cost once, then build and re-run
        ingestion as often as you like for free.
        """
        return sum(page.entry_count for page in self.iter_pages(target_count, page_size, start))

    # -- pagination --------------------------------------------------------

    def iter_pages(
        self,
        target_count: int | None = None,
        page_size: int | None = None,
        start: int = 0,
    ) -> Iterator[FeedPage]:
        """Yield pages until `target_count` entries are seen or the feed runs out.

        `start` resumes from an offset — a failed run reports the one it died on,
        and the pages before it are already cached, so resuming is cheap.
        """
        target = target_count if target_count is not None else self._settings.arxiv_target_count
        size = page_size if page_size is not None else self._settings.arxiv_page_size

        fetched = 0
        while fetched < target:
            want = min(size, target - fetched)
            page = self.fetch_page(start=start, max_results=want)
            if page.is_empty:
                logger.info("no more entries at start=%d; stopping", start)
                return

            yield page

            # Advance by what actually came back, not by what we asked for —
            # arXiv sometimes returns fewer entries than `max_results`.
            fetched += page.entry_count
            start += page.entry_count
            logger.info(
                "fetched %d/%d entries (total available: %d)",
                fetched,
                target,
                page.total_results,
            )

            if page.total_results and start >= page.total_results:
                logger.info("reached the end of the result set (%d)", page.total_results)
                return


def _page_from_xml(xml: str, start: int) -> FeedPage:
    """Rebuild a `FeedPage` from stored XML.

    Used for cached pages, which have already passed the live validation in
    `_attempt` — a cached page that no longer parses is a corrupt file, not a
    throttle, so it raises rather than retrying.
    """
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ArxivClientError(
            f"cached page for start={start} is not valid XML: {exc}", start=start
        ) from exc
    return FeedPage(
        raw_xml=xml,
        total_results=_read_total_results(root),
        entry_count=len(root.findall(_ENTRY_TAG)),
        start=start,
    )


def _read_retry_after(response: httpx.Response) -> float | None:
    """`Retry-After` in seconds, when the server bothers to send one."""
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        # The HTTP-date form is legal but arXiv does not use it; ignore rather than guess.
        return None


def _read_total_results(root: ET.Element) -> int:
    """`<opensearch:totalResults>` — the size of the whole result set."""
    element = root.find(_TOTAL_RESULTS_TAG)
    if element is None or not (element.text or "").strip():
        return 0
    try:
        return int(element.text.strip())
    except ValueError:
        return 0
