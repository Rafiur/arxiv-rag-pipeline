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
from contextvars import ContextVar

# A context variable rather than a thread local: it follows async tasks correctly,
# which thread locals do not.
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

_CONFIGURED = False

# Everything the stdlib puts on a LogRecord. Anything else was added by the call
# site and belongs in the output.
_STANDARD_FIELDS = frozenset(
    {
        "args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName",
        "levelname", "levelno", "lineno", "module", "msecs", "message", "msg", "name",
        "pathname", "process", "processName", "relativeCreated", "stack_info",
        "thread", "threadName", "taskName",
    }
)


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
            if key not in _STANDARD_FIELDS and not key.startswith("_"):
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

    import sys

    if json_output is None:
        json_output = not sys.stderr.isatty()

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter() if json_output else HumanFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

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
