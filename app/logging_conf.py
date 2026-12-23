"""Logging setup.

JSON lines, so logs are greppable by field rather than by regex. Each API request
gets an id that is attached to every line it produces and returned in the
`X-Request-ID` header, which is what makes a report of "this request failed"
actionable instead of a hunt through interleaved output.

The CLI shares the formatter but has no request id, so that field is simply
absent there rather than empty.
"""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar

# A context variable rather than a thread local: it follows async tasks correctly,
# which thread locals do not.
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

_CONFIGURED = False

# Everything the stdlib puts on a LogRecord, read off a blank one rather than
# listed by hand so it stays right across Python versions. `message` and
# `asctime` are added later, by formatting. Anything not in this set was passed
# by the call site via `extra=` and belongs in the output.
_STANDARD_FIELDS = frozenset(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {
    "message",
    "asctime",
    "taskName",
}

# Extras that are not worth a place in a structured log: uvicorn attaches an
# ANSI-coloured duplicate of its message, meant for a terminal.
_IGNORED_EXTRAS = frozenset({"color_message"})


class JsonFormatter(logging.Formatter):
    """One JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        request_id = request_id_var.get()
        if request_id:
            payload["request_id"] = request_id

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        # Anything passed via `extra=` rides along.
        for key, value in record.__dict__.items():
            if (
                key not in _STANDARD_FIELDS
                and key not in _IGNORED_EXTRAS
                and not key.startswith("_")
            ):
                payload[key] = value

        return json.dumps(payload, default=str)


class HumanFormatter(logging.Formatter):
    """Readable output for interactive CLI use."""

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s %(levelname)-8s %(name)s %(message)s",
            datefmt="%H:%M:%S",
        )


def configure_logging(level: str = "INFO", *, json_output: bool | None = None) -> None:
    """Configure root logging once. Safe to call from both the CLI and the API.

    Defaults to JSON when writing somewhere that is not a terminal — so container
    logs are structured and an interactive CLI run stays readable.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    if json_output is None:
        json_output = not sys.stderr.isatty()

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter() if json_output else HumanFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # uvicorn installs its own handlers and stops its records propagating, which
    # would leave its startup and error lines in a second, unstructured format.
    # Route them through the root handler so the process has one log format.
    for name in ("uvicorn", "uvicorn.error"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True

    # The request middleware already logs every request once, with its id and
    # duration. uvicorn's access log would say the same thing a second time, so
    # it is switched off here rather than by a flag each launcher must remember.
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.handlers.clear()
    access_logger.propagate = False

    # These two are informative at INFO but very chatty; they stay at WARNING
    # unless the whole app is in DEBUG.
    if root.level > logging.DEBUG:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

    _CONFIGURED = True


def reset_logging() -> None:
    """Let tests reconfigure. Not used at runtime."""
    global _CONFIGURED
    _CONFIGURED = False
