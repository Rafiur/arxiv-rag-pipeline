# Short names for the commands in the README. `make` with no target lists them.
#
# Two groups. The stack targets go through Docker Compose, because Postgres and
# the baked model weights live there. The check targets run on the host through
# uv, so linting does not wait on a container.

COMPOSE := docker compose
RUN     := $(COMPOSE) run --rm app
CLI     := $(RUN) arxiv-pipeline

.DEFAULT_GOAL := help
.PHONY: help up down logs ingest reindex status calibrate golden test \
        install lint format typecheck check lock

help:  ## List the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

# --- the stack ---------------------------------------------------------------

up:  ## Start Postgres, apply migrations, start the API
	$(COMPOSE) up -d --build --wait

down:  ## Stop the stack (the database volume is kept)
	$(COMPOSE) down

logs:  ## Follow the API logs
	$(COMPOSE) logs -f app

ingest:  ## Fetch papers from arXiv and upsert them
	$(CLI) ingest

reindex:  ## Embed papers whose embedding is missing or stale
	$(CLI) reindex

status:  ## Show what is stored
	$(CLI) status

calibrate:  ## Re-measure the abstain threshold against the current corpus
	$(RUN) python scripts/calibrate.py

golden:  ## Measure retrieval recall against the golden questions
	$(RUN) python scripts/golden.py

test:  ## Run the whole test suite, database-backed tests included
	$(RUN) pytest

# --- checks, on the host -----------------------------------------------------

install:  ## Create .venv from uv.lock
	uv sync --frozen

lint:  ## Lint, and verify formatting
	uv run ruff check .
	uv run ruff format --check .

format:  ## Apply formatting and safe lint fixes
	uv run ruff check --fix .
	uv run ruff format .

typecheck:  ## Strict mypy over app, scripts and migrations
	uv run mypy

check: lint typecheck  ## Everything CI checks except the tests
	uv lock --check

lock:  ## Regenerate uv.lock after changing dependencies
	uv lock
