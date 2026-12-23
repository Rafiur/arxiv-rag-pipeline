"""On-disk cache of raw arXiv feed pages.

The full dataset is about twelve successful requests. Everything after that —
re-running ingestion, testing the wipe-and-reimport path, debugging the parser
against real data — is re-parsing, not re-fetching. Without a cache, each of those
is twelve more requests into an API that has been handing out 429s, which is how
an intermittent throttle becomes a blocked afternoon.

So: every page is written to `{cache_dir}/{start}.xml` on first fetch and read
back on later runs. `--refresh` bypasses it.

**The cache is keyed on `start` alone**, which is only safe while the rest of the
query is unchanged — a page fetched with `max_results=5` must not be served to a
run asking for 100, and a page of `cs.AI` results must not be served to a query
for `cs.CL`. A `manifest.json` alongside the pages records the query parameters
they were fetched under; if the current settings disagree, the cache is treated as
empty rather than silently serving the wrong papers.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class CacheKey:
    """The query parameters a set of cached pages was fetched under."""

    search_query: str
    page_size: int
    sort_by: str
    sort_order: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CacheKey | None:
        try:
            return cls(
                search_query=str(data["search_query"]),
                page_size=int(data["page_size"]),
                sort_by=str(data["sort_by"]),
                sort_order=str(data["sort_order"]),
            )
        except (KeyError, TypeError, ValueError):
            return None


class RawPageCache:
    """Reads and writes raw feed pages under a directory."""

    def __init__(self, directory: Path, key: CacheKey) -> None:
        self._dir = Path(directory)
        self._key = key
        self._validated_key: CacheKey | None = None

    def _effective_key(self, page_size: int | None) -> CacheKey:
        """The key for this call.

        `page_size` is per-call because callers can override the configured value
        (`probe --page-size 5`). Recording the configured size while storing pages
        of a different size is precisely the mix-up the manifest is meant to catch,
        so the size actually used wins.
        """
        if page_size is None or page_size == self._key.page_size:
            return self._key
        return replace(self._key, page_size=page_size)

    @property
    def directory(self) -> Path:
        return self._dir

    def path_for(self, start: int) -> Path:
        return self._dir / f"{start}.xml"

    # -- manifest ----------------------------------------------------------

    @property
    def _manifest_path(self) -> Path:
        return self._dir / MANIFEST_NAME

    def _stored_key(self) -> CacheKey | None:
        try:
            raw = self._manifest_path.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            return CacheKey.from_dict(json.loads(raw))
        except json.JSONDecodeError:
            logger.warning("cache manifest at %s is unreadable; ignoring cache", self._dir)
            return None

    def _ensure_usable(self, key: CacheKey) -> None:
        """Make the directory safe to use for `key`.

        A mismatch discards the whole directory rather than mixing result sets —
        a half-old, half-new dataset is far harder to notice than an empty cache.
        """
        if self._validated_key == key:
            return

        stored = self._stored_key()
        if stored is None:
            if any(self._dir.glob("*.xml")):
                logger.warning("cache at %s has pages but no manifest; discarding", self._dir)
                self.clear()
            self._write_manifest(key)
        elif stored != key:
            logger.info(
                "cache at %s was built for a different query (%s, page_size=%d); discarding",
                self._dir,
                stored.search_query,
                stored.page_size,
            )
            self.clear()
            self._write_manifest(key)

        self._validated_key = key

    def _write_manifest(self, key: CacheKey) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path.write_text(
            json.dumps(asdict(key), indent=2, sort_keys=True), encoding="utf-8"
        )

    # -- pages -------------------------------------------------------------

    def read(self, start: int, page_size: int | None = None) -> str | None:
        """The cached page for this offset, or `None` if there isn't a usable one."""
        self._ensure_usable(self._effective_key(page_size))
        path = self.path_for(start)
        try:
            xml = path.read_text(encoding="utf-8")
        except OSError:
            return None
        if not xml.strip():
            logger.warning("cached page %s is empty; ignoring it", path)
            return None
        logger.info("serving start=%d from cache (%s)", start, path)
        return xml

    def write(self, start: int, xml: str, page_size: int | None = None) -> None:
        """Store a freshly fetched page.

        Written to a temporary file and moved into place, so an interrupted run
        cannot leave a half-written page that later reads as valid XML.
        """
        self._ensure_usable(self._effective_key(page_size))
        path = self.path_for(start)
        temp = path.with_suffix(".xml.partial")
        temp.write_text(xml, encoding="utf-8")
        temp.replace(path)
        logger.debug("cached start=%d to %s", start, path)

    def clear(self) -> int:
        """Delete every cached page. Returns how many were removed."""
        removed = 0
        if not self._dir.exists():
            return 0
        for path in self._dir.glob("*.xml"):
            path.unlink()
            removed += 1
        for path in self._dir.glob("*.xml.partial"):
            path.unlink()
        self._manifest_path.unlink(missing_ok=True)
        self._validated_key = None
        return removed

    def page_count(self) -> int:
        if not self._dir.exists():
            return 0
        return sum(1 for _ in self._dir.glob("*.xml"))
