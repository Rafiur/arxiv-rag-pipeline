"""The places a default is written down agree with each other.

A setting's default lives in `app/config.py`. It is repeated in `.env.example`
(as documentation), in the Dockerfile (the model weights baked into the image)
and in `docker-compose.yml` (the database the default URL points at). Repetition
drifts, and nothing fails when it does — the image just bakes one model while
the application asks for another, and downloads it on the first request.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from sqlalchemy.engine import make_url

from app import __version__
from app.config import Settings

ROOT = Path(__file__).resolve().parent.parent

# These compare files of the repository, most of which are deliberately not
# copied into the image. Inside a container there is nothing to compare, and a
# missing `.env.example` would make the first test below pass vacuously — so
# the module skips out loud instead. CI runs on a checkout and runs them all.
pytestmark = pytest.mark.skipif(
    not all(
        (ROOT / name).exists() for name in (".env.example", "Dockerfile", "docker-compose.yml")
    ),
    reason="repository-level checks: run on the host (`uv run pytest tests/test_packaging.py`)",
)

# Read by docker-compose.yml only; the application never sees them.
COMPOSE_ONLY = {"POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB", "API_PORT", "DB_PORT"}


def example_env() -> dict[str, str]:
    pairs = {}
    for line in (ROOT / ".env.example").read_text().splitlines():
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            pairs[key] = value
    return pairs


@pytest.fixture
def clean_env(monkeypatch):
    """Drop any setting exported in the developer's shell, so only files are compared."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def test_env_example_states_the_real_defaults(clean_env):
    """Loading the example file must change nothing."""
    from_example = Settings(_env_file=ROOT / ".env.example")
    defaults = Settings(_env_file=None)

    assert from_example.model_dump() == defaults.model_dump()


def test_env_example_documents_every_setting_and_nothing_else():
    documented = set(example_env()) - COMPOSE_ONLY
    actual = {name.upper() for name in Settings.model_fields}

    assert documented == actual


def test_env_example_carries_no_secret():
    assert example_env()["GEMINI_API_KEY"] == ""


def test_the_default_database_url_matches_the_compose_database():
    """So `docker compose up` works on a fresh clone with no `.env`."""
    env = example_env()
    url = make_url(Settings(_env_file=None).database_url)
    compose = (ROOT / "docker-compose.yml").read_text()

    assert (url.username, url.password, url.database) == (
        env["POSTGRES_USER"],
        env["POSTGRES_PASSWORD"],
        env["POSTGRES_DB"],
    )
    assert url.host == "db"
    for name in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
        assert f"${{{name}:-{env[name]}}}" in compose


@pytest.mark.parametrize(
    ("build_arg", "setting"),
    [("EMBEDDING_MODEL", "embedding_model"), ("RERANK_MODEL", "rerank_model")],
)
def test_the_image_bakes_the_models_the_application_uses(build_arg, setting):
    dockerfile = (ROOT / "Dockerfile").read_text()
    baked = re.search(rf"^ARG {build_arg}=(\S+)$", dockerfile, re.MULTILINE)

    assert baked is not None
    assert baked.group(1) == getattr(Settings(_env_file=None), setting)


def test_the_version_has_one_source():
    """pyproject.toml reads it from the package instead of repeating it."""
    pyproject = (ROOT / "pyproject.toml").read_text()

    assert 'version = { attr = "app.__version__" }' in pyproject
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)
