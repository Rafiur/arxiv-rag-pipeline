FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

# Dependencies first, in their own layer: editing source should not reinstall them.
# Only pyproject.toml is copied here, with a stub package so the build backend is happy.
COPY pyproject.toml ./
RUN mkdir -p app && touch app/__init__.py \
    && pip install --no-cache-dir -e ".[dev]"

# NOTE: the fastembed ONNX model pre-fetch layer belongs here (stage 11), so the
# container starts deterministically instead of stalling on a HuggingFace download
# during the first /ask. It is deliberately absent until the RAG stage actually
# needs those weights — baking a few hundred MB into every rebuild before then
# buys nothing.

COPY app ./app
# alembic.ini and migrations/ are copied here once the schema stage lands.

# Run as a non-root user.
RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /srv
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
