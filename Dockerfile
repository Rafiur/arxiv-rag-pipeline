# syntax=docker/dockerfile:1

# Two images from one file:
#   runtime (the default)  dependencies from uv.lock, the application, nothing else
#   dev                    the same, plus the test and lint tooling
# `docker build .` gives the runtime image. docker-compose.yml builds `dev`,
# because that stack is also where the tests run.

ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.14.0

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# ---------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    FASTEMBED_CACHE_PATH=/opt/models/fastembed \
    HF_HOME=/opt/models/huggingface

# The non-root user exists before anything is written, so files are created
# with the right owner. A `chown -R` at the end would instead copy every file
# it touches, model weights included, into a second layer.
# /srv/data is where raw feed pages are cached. It is created here, owned by
# that user, so that a volume mounted over it inherits a writable directory.
RUN useradd --create-home --uid 1000 appuser \
    && install -d -o appuser -g appuser /srv /srv/data /opt/models

WORKDIR /srv
COPY --from=uv /uv /usr/local/bin/uv

# Dependencies first, in their own layer: editing source must not reinstall
# them. `--frozen` installs exactly what uv.lock pins and fails if the lock is
# missing, so two builds of one commit cannot resolve to different versions.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Bake the ONNX weights into the image so the container starts deterministically
# instead of stalling on a HuggingFace download during the first request — or
# failing outright behind a firewall. Costs image size and about a minute of
# build time; buys a container that behaves the same on every machine.
# The defaults must match app/config.py; tests/test_packaging.py checks they do.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG RERANK_MODEL=jinaai/jina-reranker-v1-turbo-en
USER appuser
RUN python -c "\
from fastembed import TextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('${EMBEDDING_MODEL}'); \
TextCrossEncoder('${RERANK_MODEL}')"
USER root

# ---------------------------------------------------------------------------
FROM base AS app

COPY --chown=appuser:appuser alembic.ini README.md ./
COPY --chown=appuser:appuser migrations ./migrations
COPY --chown=appuser:appuser scripts ./scripts
COPY --chown=appuser:appuser app ./app

# Installs the project itself (dependencies are already in place), which is
# what puts the `arxiv-pipeline` command on PATH.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

EXPOSE 8100

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8100"]

# ---------------------------------------------------------------------------
FROM app AS dev

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen
COPY --chown=appuser:appuser tests ./tests

USER appuser

# ---------------------------------------------------------------------------
FROM app AS runtime

USER appuser

# Liveness only: is this process serving. Whether its database is reachable is
# `/health`, which is for a load balancer to act on, not a restart policy.
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/livez', timeout=2)"]
