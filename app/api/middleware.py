"""Request context: an id on every log line and every response, failures included.

Written as plain ASGI rather than with Starlette's `@app.middleware("http")`
decorator, for one reason: the decorator form cannot see an unhandled exception
through to a response. The request id would be reset before the 500 is logged
and never attached to it — losing the id on exactly the requests someone will
later ask about. Here the middleware catches the failure itself, so the 500, its
log line and its `X-Request-ID` header all carry the same id.
"""

from __future__ import annotations

import logging
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.logging_conf import request_id_var

logger = logging.getLogger("app.api.access")

REQUEST_ID_HEADER = "X-Request-ID"

# An inbound id is echoed into logs and a response header, so it is treated as
# untrusted input: a short token from a conservative alphabet, or it is ignored.
_ACCEPTABLE_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def _request_id(scope: Scope) -> str:
    """Honour a well-formed inbound id so callers can correlate; otherwise mint one."""
    incoming = Headers(scope=scope).get(REQUEST_ID_HEADER, "")
    if _ACCEPTABLE_REQUEST_ID.fullmatch(incoming):
        return incoming
    return uuid.uuid4().hex[:12]


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _request_id(scope)
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        method, path = scope["method"], scope["path"]
        status_code: int | None = None

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            try:
                await self.app(scope, receive, send_with_request_id)
            except Exception:
                # Stack traces belong in the logs, not in a response body.
                logger.exception("unhandled error on %s %s", method, path)
                if status_code is not None:
                    # Headers are already on the wire; there is no clean response
                    # left to send, so let the server close the connection.
                    raise
                response = JSONResponse({"detail": "internal server error"}, status_code=500)
                await response(scope, receive, send_with_request_id)
            logger.info(
                "%s %s -> %s",
                method,
                path,
                status_code,
                extra={
                    "http_method": method,
                    "path": path,
                    "status": status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
        finally:
            request_id_var.reset(token)
