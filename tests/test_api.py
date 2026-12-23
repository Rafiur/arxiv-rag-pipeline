"""Cross-cutting HTTP behaviour: request ids, error mapping, liveness.

None of this needs a database or a model. Routes that would touch either are
replaced with small ones registered on a fresh app, so each test controls
exactly what the handler does.
"""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from app.api.main import create_app
from app.api.middleware import REQUEST_ID_HEADER
from app.logging_conf import JsonFormatter, configure_logging, request_id_var, reset_logging


@pytest.fixture
def application():
    return create_app()


@pytest.fixture
def client(application):
    with TestClient(application) as test_client:
        yield test_client


# --- request ids ------------------------------------------------------------


def test_every_response_carries_a_request_id(client):
    response = client.get("/")

    assert len(response.headers[REQUEST_ID_HEADER]) == 12


def test_a_callers_request_id_is_honoured(client):
    """So a caller can correlate its own logs with ours."""
    response = client.get("/", headers={REQUEST_ID_HEADER: "trace-abc.123"})

    assert response.headers[REQUEST_ID_HEADER] == "trace-abc.123"


@pytest.mark.parametrize(
    "hostile",
    [
        "x" * 65,  # unbounded length
        "id with spaces",
        "id\twith\ttabs",
        '{"level":"ERROR"}',  # would pass for a log record of its own
        "",
    ],
)
def test_a_malformed_request_id_is_replaced_not_echoed(client, hostile):
    """It ends up in a header and in every log line, so it is untrusted input."""
    response = client.get("/", headers={REQUEST_ID_HEADER: hostile})

    assert response.headers[REQUEST_ID_HEADER] != hostile
    assert len(response.headers[REQUEST_ID_HEADER]) == 12


def test_log_lines_inside_a_request_carry_its_id(application, client, caplog):
    seen: list[str | None] = []

    @application.get("/probe")
    def probe() -> dict[str, str]:
        # A sync route runs in a worker thread; the id has to follow it there.
        seen.append(request_id_var.get())
        return {}

    response = client.get("/probe", headers={REQUEST_ID_HEADER: "abc"})

    assert seen == ["abc"]
    assert response.headers[REQUEST_ID_HEADER] == "abc"


def test_the_request_id_does_not_leak_between_requests(client):
    first = client.get("/").headers[REQUEST_ID_HEADER]
    second = client.get("/").headers[REQUEST_ID_HEADER]

    assert first != second
    assert request_id_var.get() is None


def test_each_request_is_logged_once_with_status_and_duration(client, caplog):
    with caplog.at_level(logging.INFO, logger="app.api.access"):
        client.get("/livez", headers={REQUEST_ID_HEADER: "abc"})

    (record,) = [r for r in caplog.records if r.name == "app.api.access"]
    assert record.http_method == "GET"
    assert record.path == "/livez"
    assert record.status == 200
    assert record.duration_ms >= 0


# --- unhandled errors -------------------------------------------------------


@pytest.fixture
def failing(application, client):
    """A route that raises whatever the test asks it to."""
    holder: dict[str, Exception] = {}

    @application.get("/boom")
    def boom() -> None:
        raise holder["error"]

    def trigger(error: Exception):
        holder["error"] = error
        return client.get("/boom", headers={REQUEST_ID_HEADER: "req-1"})

    return trigger


def test_an_unhandled_error_is_a_plain_500(failing):
    """Stack traces belong in the logs, not in a response body."""
    response = failing(RuntimeError("secret internal detail"))

    assert response.status_code == 500
    assert response.json() == {"detail": "internal server error"}
    assert "secret internal detail" not in response.text


def test_a_500_still_carries_the_request_id(failing):
    """The failed requests are the ones someone will ask about."""
    assert failing(RuntimeError("x")).headers[REQUEST_ID_HEADER] == "req-1"


def test_a_500_is_logged_with_its_traceback_and_request_id(failing, caplog):
    with caplog.at_level(logging.INFO, logger="app.api.access"):
        failing(RuntimeError("the actual cause"))

    error = next(r for r in caplog.records if r.levelno == logging.ERROR)
    line = json.loads(JsonFormatter().format(error))
    assert "the actual cause" in line["exception"]

    access = next(r for r in caplog.records if getattr(r, "status", None) == 500)
    assert access.path == "/boom"


# --- database errors --------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        OperationalError("SELECT 1", {}, Exception("connection refused")),
        PoolTimeoutError("QueuePool limit of size 5 overflow 10 reached"),
    ],
)
def test_an_unavailable_database_is_503(failing, error):
    """The request was fine; the dependency was not. Callers can retry a 503."""
    response = failing(error)

    assert response.status_code == 503
    assert response.json() == {"detail": "database unavailable"}
    assert response.headers[REQUEST_ID_HEADER] == "req-1"


def test_a_broken_query_is_a_500_not_a_503(failing):
    """A bad statement is our bug. Calling it "unavailable" would hide it behind
    a status that tells callers and dashboards to just try again."""
    response = failing(ProgrammingError("SELEC 1", {}, Exception("syntax error")))

    assert response.status_code == 500


# --- one log format ---------------------------------------------------------


class _Collector(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.names.append(record.name)


@pytest.fixture
def root_output():
    """What reaches the process's one log handler, after a fresh `configure_logging`."""
    reset_logging()
    configure_logging("INFO", json_output=True)
    collector = _Collector()
    logging.getLogger().addHandler(collector)
    yield collector.names
    logging.getLogger().removeHandler(collector)
    reset_logging()


def test_uvicorn_startup_and_error_logs_use_the_application_format(root_output):
    """Left alone, uvicorn writes its own lines in a second, unstructured format."""
    logging.getLogger("uvicorn.error").info("Application startup complete.")

    assert root_output == ["uvicorn.error"]


def test_uvicorn_does_not_log_each_request_a_second_time(root_output):
    """The middleware already logs every request, with its id and duration."""
    logging.getLogger("uvicorn.access").info('127.0.0.1 - "GET / HTTP/1.1" 200')

    assert root_output == []


def test_json_log_lines_carry_extra_fields_and_the_request_id():
    record = logging.LogRecord("app.test", logging.INFO, __file__, 1, "answered", None, None)
    record.llm_ms = 12.5
    token = request_id_var.set("req-9")
    try:
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)

    assert line["message"] == "answered"
    assert line["llm_ms"] == 12.5
    assert line["request_id"] == "req-9"


def test_terminal_colour_codes_are_kept_out_of_json_logs():
    """uvicorn attaches an ANSI-coloured copy of its message to each record."""
    record = logging.LogRecord("uvicorn.error", logging.INFO, __file__, 1, "started", None, None)
    record.color_message = "\x1b[1mstarted\x1b[0m"

    assert "color_message" not in json.loads(JsonFormatter().format(record))


# --- liveness ---------------------------------------------------------------


def test_liveness_needs_no_database(client):
    """Nothing is overridden here and no database is running; it must still answer."""
    response = client.get("/livez")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_the_openapi_schema_builds(client):
    """Catches a route whose annotations FastAPI cannot turn into a schema."""
    schema = client.get("/openapi.json").json()

    assert {"/ask", "/health", "/livez", "/stats/papers-over-time"} <= set(schema["paths"])
    assert "503" in schema["paths"]["/ask"]["post"]["responses"]
