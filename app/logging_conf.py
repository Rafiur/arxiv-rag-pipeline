"""Logging setup.

Deliberately minimal for now — stage 16 replaces the formatter with a structured
one. Call sites use plain `logging.getLogger(__name__)` and will not change.
"""

from __future__ import annotations

import logging

_CONFIGURED = False


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging once. Safe to call from both the CLI and the API."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s %(message)s",
        datefmt="%H:%M:%S",
    )
    _CONFIGURED = True
