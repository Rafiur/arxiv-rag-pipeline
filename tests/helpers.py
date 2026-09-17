"""Shared test helpers.

Kept out of `conftest.py` because these are plain functions and classes rather
than fixtures, and out of the test modules so neither has to import the other.
"""

from __future__ import annotations

ATOM_TEMPLATE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
  <opensearch:totalResults>{total}</opensearch:totalResults>
  <opensearch:startIndex>{start}</opensearch:startIndex>
  {entries}
</feed>
"""

ENTRY = "<entry><id>http://arxiv.org/abs/2401.{n:05d}v1</id><title>Paper {n}</title></entry>"


def feed(*, entries: int, total: int = 100, start: int = 0) -> str:
    """A minimal but correctly-namespaced Atom feed with `entries` entries."""
    body = "\n".join(ENTRY.format(n=start + i) for i in range(entries))
    return ATOM_TEMPLATE.format(total=total, start=start, entries=body)


class FakeClock:
    """A monotonic clock that only advances when something sleeps on it.

    Lets throttle and backoff be asserted exactly, without the suite waiting out
    a real 30-second retry.
    """

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds
