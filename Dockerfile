FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

# Keep the model caches inside /srv so the chown near the end reaches them.
# Left in /tmp they stay root-owned and the non-root runtime user cannot write
# them, which surfaces as 'Permission denied' warnings on every model load.
ENV FASTEMBED_CACHE_PATH=/srv/.cache/fastembed
ENV HF_HOME=/srv/.cache/huggingface


# Dependencies first, in their own layer: editing source should not reinstall them.
# Only pyproject.toml is copied here, with a stub package so the build backend is happy.
COPY pyproject.toml ./
RUN mkdir -p app && touch app/__init__.py \
    && pip install --no-cache-dir -e ".[dev]"

# Bake the ONNX weights into the image so the container starts deterministically
# instead of stalling on a HuggingFace download during the first request — or
# failing outright behind a firewall. Costs image size and about a minute of build
# time; buys a container that behaves the same on every machine.
# Note the import path: TextCrossEncoder is not at the fastembed package root.
RUN python -c "\
from fastembed import TextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('BAAI/bge-small-en-v1.5'); \
TextCrossEncoder('jinaai/jina-reranker-v1-turbo-en')"

COPY app ./app
COPY alembic.ini ./
COPY migrations ./migrations
COPY scripts ./scripts

# Run as a non-root user.
RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /srv
USER appuser

EXPOSE 8100

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8100"]
