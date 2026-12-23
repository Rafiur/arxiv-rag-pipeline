# arxiv-rag-pipeline

Pulls papers from the live [arXiv API](https://info.arxiv.org/help/api/index.html), normalises them
into a relational schema, serves aggregations computed in the database, and answers free-text
questions about the corpus with retrieval-augmented generation.

**The only credential the system needs is `GEMINI_API_KEY`, and only for `POST /ask`.** Ingestion,
storage, aggregation, embedding and reranking all run with no key at all.

## Contents

[Architecture](#architecture) · [Prerequisites](#prerequisites) · [Quickstart](#quickstart) ·
[Environment variables](#environment-variables) · [Ingesting from arXiv](#ingesting-from-arxiv) ·
[Operating against an unreliable upstream](#operating-against-an-unreliable-upstream) ·
[Preprocessing: Atom to records](#preprocessing-atom-to-records) ·
[Running ingestion](#running-ingestion) · [Database schema](#database-schema) ·
[Aggregation API](#aggregation-api) ·
[RAG: retrieval design and threshold calibration](#rag-retrieval-design-and-threshold-calibration) ·
[Operability](#operability) · [Development](#development) ·
[Design decisions](#design-decisions) ·
[Assumptions and interpretations](#assumptions-and-interpretations) ·
[Known limitations](#known-limitations) ·
[What I would improve with more time](#what-i-would-improve-with-more-time)

If you are reviewing this and want the short path: [Quickstart](#quickstart) to run it,
[Design decisions](#design-decisions) for the reasoning,
[Known limitations](#known-limitations) for what it does not do.

## Architecture

```
                 ┌───────────────────────┐
  arXiv Atom API │  app/arxiv/client.py  │  throttle · 429 backoff · paginate
  ──────────────▶│  app/arxiv/cache.py   │  raw pages ──▶ data/raw/{start}.xml
                 │  app/arxiv/parser.py  │  Atom XML ──▶ PaperRecord
                 └───────────┬───────────┘
                             │
                 ┌───────────▼───────────┐
                 │   app/ingest/         │  idempotent upsert on arxiv_id
                 └───────────┬───────────┘
                             │
                 ┌───────────▼───────────────────────────────┐
                 │  Postgres 16 + pgvector                   │
                 │  papers · authors · categories · joins    │
                 │  paper_embeddings  vector(384)            │
                 └───────────┬───────────────────────────────┘
                             │
           ┌─────────────────┴─────────────────┐
           │                                   │
 ┌─────────▼─────────┐              ┌──────────▼──────────┐
 │  GET /stats/*     │              │  POST /ask          │
 │  GROUP BY in SQL  │              │  retrieve → rerank  │
 │  GET /health      │              │  → abstain / answer │
 └───────────────────┘              └─────────────────────┘
```

One container is both the relational store and the vector store. See
[Design decisions](#design-decisions) for why that is pgvector and not FAISS.

## Prerequisites

- Docker with Compose v2.24 or newer
- A Gemini API key, for `POST /ask` only
- Optional, for linting and type-checking on the host: [uv](https://docs.astral.sh/uv/)

## Quickstart

```bash
docker compose up -d --wait   # Postgres + pgvector, migrations, then the API
docker compose ps -a          # db healthy, migrate exited 0, app healthy
```

That is the whole setup. `up` runs a one-shot `migrate` service before the API starts, so the
schema is in place with no manual step, and every setting has a default, so no `.env` is needed
to start. To change one — or to set `GEMINI_API_KEY` for `/ask` — copy the template and edit it:

```bash
cp .env.example .env
```

Both published ports are bound to `127.0.0.1`. If `8100` or `5432` are already in use on your
machine, set `API_PORT` / `DB_PORT` in `.env` to anything free; they change only what is published
on the host.

Check the arXiv client against the live API without touching the database:

```bash
docker compose run --rm app arxiv-pipeline probe --pages 2 --page-size 5
```

Pages fetched this way are cached in a Docker volume, so running it again costs no upstream
requests. Add `--refresh` to force a live fetch.

Then ingest, embed, and ask:

```bash
docker compose run --rm app arxiv-pipeline ingest    # ~12 requests, about a minute
docker compose run --rm app arxiv-pipeline reindex   # embed the corpus
docker compose run --rm app arxiv-pipeline status

curl -s localhost:8100/stats/top-categories
curl -s -X POST localhost:8100/ask -H 'Content-Type: application/json' \
  -d '{"question": "What work is there on chain-of-thought monitoring?"}'
```

`/ask` needs `GEMINI_API_KEY`; everything else runs without one.

The same commands have short names — `make up`, `make ingest`, `make reindex`, `make status`,
`make test` — and `make` on its own lists them.

### Running the tests

```bash
docker compose run --rm app pytest        # or: make test
```

Most of the suite needs neither Docker nor network — the arXiv client is driven through
`httpx.MockTransport` with an injected clock, so throttling and backoff are asserted rather than
waited out, and the three models behind `/ask` are replaced with fakes. Two markers cover the
rest:

| Marker | Needs | Without it |
|---|---|---|
| `integration` | a Postgres with pgvector | skipped, with the reason shown |
| `slow` | the real embedding model (downloaded on first use) | deselect with `-m "not slow"` |

The database-backed tests create and migrate their own `<database>_test` database, so they never
touch an ingested corpus, and they run the real Alembic migrations rather than `create_all`.
`tests/test_packaging.py` compares repository files that are not copied into the image, so it
skips inside the container, saying so, and runs on the host and in CI.

To run on the host you need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/):

```bash
uv sync                                   # .venv, from uv.lock
uv run pytest -m "not slow"               # database tests skip unless one is reachable
TEST_DATABASE_URL=postgresql+psycopg://arxiv:change-me@localhost:5432/arxiv uv run pytest
```

## Environment variables

Every variable lives in `.env.example`; copy it to `.env` and fill in. `.env` is gitignored and
must never be committed.

**Precedence is environment variable → `.env` → the default in `app/config.py`.** The values in
`config.py` are fallbacks, not hardcoded settings: the application starts and the whole test
suite runs with no `.env` present at all, which is what keeps `pytest` free of environment
setup and lets `docker compose up` work on a fresh clone. `.env` carries what is genuinely
deployment-specific — the database URL, the API key, host ports — and overrides anything it
names.

The cost of that arrangement is two places a default is written down, and two copies drift. So
the template is checked rather than trusted: `tests/test_packaging.py` loads `.env.example` as
if it were a real `.env` and fails unless the result is identical to the built-in defaults, and
unless it documents every setting and no others. An out-of-range value (`ARXIV_PAGE_SIZE=0`,
`RAG_TOP_K` larger than `RAG_CANDIDATE_K`) is rejected at startup, naming the variable.

If you have an old `.env`, diff it against the template before assuming a setting is active:

```bash
diff <(grep -o '^[A-Z_]*' .env.example | sort) <(grep -o '^[A-Z_]*' .env | sort)
```

| Variable | Default | Purpose |
|---|---|---|
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | `arxiv` / `change-me` / `arxiv` | Credentials for the `db` container |
| `DATABASE_URL` | `postgresql+psycopg://arxiv:change-me@db:5432/arxiv` | SQLAlchemy URL; must match the three above |
| `DB_POOL_SIZE` / `DB_MAX_OVERFLOW` / `DB_POOL_TIMEOUT` / `DB_POOL_RECYCLE` | `5` / `10` / `30` / `1800` | Connection pool — see [Connection pooling](#connection-pooling) |
| `ARXIV_API_URL` | `https://export.arxiv.org/api/query` | The endpoint; HTTPS on purpose — see [Assumptions](#assumptions-and-interpretations) |
| `ARXIV_CATEGORIES` | `cs.AI,cs.LG,cs.CL` | Comma-separated; becomes `cat:cs.AI OR cat:cs.LG OR …` |
| `ARXIV_TARGET_COUNT` | `1200` | How many papers a full ingest aims for |
| `ARXIV_PAGE_SIZE` | `100` | Entries per request; arXiv's own ceiling is higher but 100 is polite |
| `ARXIV_MIN_REQUEST_INTERVAL` | `5.0` | Seconds between requests. arXiv documents ≥3; we use 5 — see below |
| `ARXIV_MAX_RETRIES` | `5` | Total attempts per page, first try included |
| `ARXIV_BACKOFF_BASE_SECONDS` | `30` | Throttle backoff start; doubles each attempt. Ignored when `Retry-After` is sent |
| `ARXIV_TIMEOUT` | `60` | Read timeout per request; generous because arXiv stalls 10–20 s when throttling |
| `ARXIV_RAW_CACHE_DIR` | `data/raw` | Raw feed pages cached here so re-runs cost no upstream requests |
| `ARXIV_CONTACT_EMAIL` | _(unset)_ | Optional; appended to the `User-Agent` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed model, ONNX, CPU. Must be 384-dimensional: the width is part of the column type, and `reindex` refuses a model of another width with a message saying so |
| `RERANK_MODEL` | `jinaai/jina-reranker-v1-turbo-en` | Cross-encoder used to rerank vector candidates. 0.15 GB; `bge-reranker-base` is 1.04 GB |
| `GEMINI_API_KEY` | _(unset)_ | Required only for `POST /ask` |
| `GEMINI_MAX_RETRIES` / `GEMINI_BACKOFF_SECONDS` | `3` / `2.0` | Retry on 429 and 5xx; the server's own retry hint wins when it sends one |
| `GEMINI_MODEL` | `gemini-flash-lite-latest` | An alias, and the lite tier — see [Choosing the model](#choosing-the-model) |
| `GEMINI_TIMEOUT` | `30` | Seconds allowed per attempt. The SDK's own default is to wait indefinitely |
| `GEMINI_MAX_RETRY_WAIT` | `20` | The longest one request will sleep between attempts; a longer provider hint fails the request at once with `Retry-After` |
| `RAG_CANDIDATE_K` | `20` | Candidates pulled by vector search before reranking |
| `RAG_TOP_K` | `5` | Documents that survive reranking and enter the prompt |
| `RAG_MIN_RERANK_SCORE` | `-3.0` | Abstain below this. Measured with `scripts/calibrate.py`, not guessed — see the RAG section |
| `RAG_PRELOAD_MODELS` | `false` | Load both models at API startup instead of on the first `/ask` (about ten seconds either way) |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` |
| `API_PORT` / `DB_PORT` | `8100` / `5432` | Host ports Compose publishes on, bound to `127.0.0.1`. Change them if those ports are taken; nothing inside the Docker network uses them |

### Connection pooling

The pool is configured explicitly rather than left to SQLAlchemy's defaults, because two of those
defaults are liabilities in a long-running service:

| Setting | Default | Here | Why |
|---|---|---|---|
| `pool_recycle` | `-1` (never) | `1800` | Connections that live forever get dropped silently by proxies, NAT tables or a server idle timeout, and the application discovers it as a failed query. Retiring them under that horizon avoids the class entirely |
| `pool_pre_ping` | off | on | A trivial round trip per checkout turns a dead connection into a transparent reconnect rather than a failed request. The ingest CLI can sit idle through a 240-second throttle backoff, which is exactly when connections go stale |
| `pool_size` / `max_overflow` | 5 / 10 | 5 / 10 | Unchanged, but now stated: **15 connections per worker process** |
| `pool_timeout` | 30s | 30s | Fail a checkout rather than queue behind a drained pool forever |

The ceiling matters when scaling. Postgres here allows 100 connections with 3 reserved, and each
worker holds its own pool — so roughly six workers saturate the server. Raise `max_connections`, or
lower `DB_POOL_SIZE`, before scaling past that. All four are settable from `.env`.

## Ingesting from arXiv

`app/arxiv/client.py` handles transport only: throttling, retries, pagination, caching. Turning a
feed into records is the parser's job.

**Throttling.** A monotonic-clock limiter spaces requests by `ARXIV_MIN_REQUEST_INTERVAL`, retries
included, with one request in flight at a time — no threads, no `asyncio.gather`. The monotonic
clock matters: the wall clock can jump backwards and would then let a burst through.

**Pagination.** `start` advances by the number of entries actually returned, not by the number
requested, because arXiv sometimes returns fewer. `<opensearch:totalResults>` stops the loop.

**Sort order.** `sortBy=lastUpdatedDate&sortOrder=descending` rather than `submittedDate`, so that
newly *revised* papers resurface alongside newly submitted ones — which is what the "support
updating the dataset" requirement actually needs.

## Operating against an unreliable upstream

The arXiv API returned `429 Rate exceeded` for roughly eight continuous hours during development,
including to requests spaced well beyond the documented one-every-three-seconds. This is a known
server-side capacity condition rather than a per-client quota — arXiv describe "Rate exceeded" as a
signal about total load on their infrastructure. Everything below is a response to behaviour
observed against the live API, not to the documentation.

**What the API actually does when unhappy**

| Observed | Consequence for the client |
|---|---|
| `429` with `content-type: text/html` and body `Rate exceeded.` | Status code alone is not enough; the body has to be checked |
| **`200`** whose body is the plain text `Rate exceeded.` | "Did this parse as an Atom feed" is part of the success check |
| No `Retry-After` header on the 429 | Backoff has to be chosen, not read off the response |
| Empty `<feed>` with a `200`, intermittently | Indistinguishable from genuine end-of-results at a glance |
| Cached (Fastly `X-Cache: HIT`) responses still served while origin refuses | A single successful request does **not** prove the limit has lifted |

That last row cost the most time. A naive "is it back up yet?" probe against a common URL keeps
returning `200` from the CDN edge while every uncached request is still refused. Any such check has
to vary a parameter to force `X-Cache: MISS`, or it measures nothing.

**What the client does about it**

- **GET, never POST.** POST bypasses Fastly's cache and reaches the origin every time, which draws
  429s far sooner. Every request here is a cache-friendly GET.
- **One connection, 5-second spacing.** `ARXIV_MIN_REQUEST_INTERVAL` defaults to 5 rather than the
  documented 3. Twelve requests for the full dataset is still under a minute, so the margin is
  nearly free.
- **Backoff split by cause.** A 5xx or dropped connection is usually transient and gets a short
  2s/4s/8s ladder. A throttle response backs off from `ARXIV_BACKOFF_BASE_SECONDS` and doubles —
  30s, 60s, 120s, 240s — or honours `Retry-After` when one is present. A 2s/4s backoff simply burns
  every attempt inside the penalty window.
- **A 4xx raises immediately.** A malformed request does not improve on repetition.
- **A 429 is never treated as end-of-results.** See below — this is the important one.
- **Raw pages are cached to disk.** See below.

**The failure that matters is silent truncation, not crashing**

Pagination ends when a page comes back empty. arXiv also returns empty feeds under load. So a
sequence of "throttled, throttled, empty" during retries is entirely realistic — and if the client
treats that final empty response as end-of-results, it stops, reports success, and hands the
storage layer a dataset containing one page out of twelve. Nothing downstream can tell the
difference between that and a genuinely small result set.

This client therefore ends pagination **only when every attempt for a page came back empty**. If any
attempt in the sequence was throttled or errored, it raises instead, carrying the offset it died on:

```
arXiv request failed after 5 attempts (start=700): http 429.
Resume from start=700 once the API recovers.
```

A loud crash at page seven is recoverable. A quiet success with 8% of the data is not.
`tests/test_arxiv_client.py` pins this behaviour directly — the regression test reproduces the
429/429/empty sequence and asserts it raises.

**Raw feed pages are cached to disk**

The full dataset is about twelve successful requests. Everything after that — re-running ingestion,
testing the wipe-and-reimport path, debugging the parser against real data — is re-parsing, not
re-fetching. Without a cache, each of those is twelve more requests into a rate-limited API, which
is exactly how an intermittent throttle becomes a blocked afternoon.

Every page is written to `${ARXIV_RAW_CACHE_DIR}/{start}.xml` on first fetch and read back on later
runs. `--refresh` bypasses the read and fetches live, still updating the cache for next time.

A `manifest.json` beside the pages records the query they were fetched under — search query, page
size, sort order. If the current settings disagree, the whole directory is discarded rather than
serving pages from a different result set. That check is load-bearing: `probe --page-size 5` would
otherwise leave five-entry pages that a later hundred-entry ingest would happily accept, silently
ingesting 5% of each page.

Under Compose the cache directory is a named volume (`rawcache`) rather than a folder in the
checkout. Docker creates a missing bind-mount directory owned by root, which the image's non-root
user cannot write to on Linux; a named volume inherits the right owner from the image and works
on any host. `ingest --refresh` refetches, and `reset --yes --include-cache` empties it.

**If you hit sustained 429s**, waiting is the only fix — it is an IP-level condition on the API
endpoint specifically (`arxiv.org` and the OAI-PMH endpoint kept answering normally throughout).
Raising `ARXIV_MIN_REQUEST_INTERVAL` helps avoid entering that state; it does not shorten it.

## Preprocessing: Atom to records

`app/arxiv/parser.py` is a pure function over a string — no network, no database, no clock. That is
why `app/arxiv/client.py` hands back the raw feed untouched instead of parsing as it fetches: the
whole parser is testable against a saved fixture with nothing running.

`parse_feed(xml) -> list[PaperRecord]`, where each record carries the paper, its ordered authors and
its categories. Every normalisation rule below exists because the naive version is wrong:

| Rule | Why |
|---|---|
| **Strip the version from the id** — `…/abs/2401.12345v2` → `2401.12345`, `version=2` | `v1` and `v2` are the same paper. Keying on the versioned string silently breaks idempotency the first time a paper is revised, which is exactly the case the brief asks us to handle |
| **Handle pre-2007 identifiers** — `…/abs/cs.LG/0001001v2` → `cs.LG/0001001` | Sorting by `lastUpdatedDate` means a revised 2004 paper can surface in a modern category query. A regex written only for `NNNN.NNNNN` mangles it |
| **Collapse whitespace** in title and abstract | Abstracts arrive hard-wrapped with leading indentation. This is the whole of the "light text cleanup" |
| **Timestamps are timezone-aware UTC** | They land in `timestamptz` columns; a naive datetime gets reinterpreted in the server's zone |
| **Absent optional fields are `None`, never `""`** | Most papers have no DOI or journal reference, and `""` would misrepresent that as a known-empty value |
| **`content_hash` is computed *after* normalisation** | A re-wrapped abstract must not read as a content change, or every reformat triggers a pointless re-embed |

**One bad entry must not cost a page of a hundred.** Entries missing a required field, carrying an
unreadable timestamp, or bearing an unrecognisable identifier are skipped with a warning and the
rest of the feed still parses. Only genuinely malformed XML raises. arXiv also reports query errors
as a well-formed feed containing a single entry whose id points at `arxiv.org/api/errors` — those
are detected and skipped rather than stored as a paper titled "Error".

Author identity is handled by `author_name_key()`: lowercased, punctuation stripped, whitespace
collapsed, accents folded, so `Y. LeCun`, `Y.  LeCun` and `y lecun` converge on one key. This is
deliberately crude and its limits are named under [Known limitations](#known-limitations).

## Running ingestion

```bash
docker compose up -d --wait                          # db migrated automatically
docker compose run --rm app arxiv-pipeline ingest
docker compose run --rm app arxiv-pipeline status
```

| Command | What it does |
|---|---|
| `ingest [--target N] [--page-size N] [--start N] [--refresh]` | Fetch, parse and upsert. Safe to re-run |
| `reindex [--all] [--batch-size N]` | Embed papers whose embedding is missing, stale, or from another model. Commits per batch, so an interrupted run resumes |
| `reset --yes [--include-cache]` | Wipe papers, authors, categories, links and embeddings |
| `status` | Row counts, papers awaiting embedding, date range, cached pages |
| `probe [--pages N] [--page-size N] [--out PATH]` | Exercise the client without touching the database |

`--start` resumes from the offset a failed run reported. Pages already fetched are cached, so a
resumed run re-reads them from disk rather than from the API.

`reset` deliberately **keeps** the raw page cache. Wiping the database is routine; re-fetching a
dozen pages from a rate-limited API to recover from it is not. `--include-cache` opts in.

### Idempotency and change detection

Re-running ingestion is safe by construction. `papers.arxiv_id` is the **version-stripped**
identifier and carries a unique constraint, so the upsert is
`INSERT … ON CONFLICT (arxiv_id) DO UPDATE`. `2401.12345v1` and `2401.12345v2` are the same paper;
keying on the versioned string would silently duplicate every revision.

Each incoming record is classified against what is stored:

| Comparison | Meaning | Action |
|---|---|---|
| `updated_at` unchanged **and** `content_hash` unchanged | nothing moved | skipped entirely |
| `updated_at` moved, `content_hash` unchanged | metadata-only revision | row updated, **embedding kept** |
| `content_hash` moved | the text itself changed | row updated, **embedding deleted** |

That last row is what makes re-indexing incremental: only papers whose title or abstract actually
changed get re-embedded, not all 1,200. And the middle row matters just as much — without it, every
upstream metadata touch would trigger a pointless re-encode.

`first_seen_at` is ours rather than arXiv's and survives every later revision; `last_ingested_at`
records the most recent run that touched the row.

Two properties hold beyond the current corpus size, and both are tested:

- **Statement size does not grow with the run.** Postgres caps a statement at 65,535 bind
  parameters, and a multi-row `INSERT` spends one per column per row — so a single statement for
  the whole run works at 1,200 papers and fails outright near 5,000. Papers are written 500 at a
  time and no statement carries more than 1,000 rows. A run is still one transaction: it lands
  completely or not at all.
- **Overlapping runs queue instead of colliding.** Each run takes a transaction-scoped advisory
  lock. Without it, a scheduled run starting while a manual one is still going would have both
  rewriting the same link rows and failing on the join tables' primary keys.

A run reports what it did:

```
  papers seen             1200
  inserted                0
  updated                 1
  unchanged               1199
  duplicate ids in feed   0
  authors created         0
  categories created      0
  embeddings invalidated  1
```

## Database schema

```
        ┌────────────────────┐
        │ authors            │
        │ id, full_name      │
        │ name_key  UNIQUE   │
        └─────────┬──────────┘
                  │
        ┌─────────▼──────────┐        ┌─────────────────────────┐
        │ paper_authors      │        │ papers                  │
        │ paper_id  ─────────┼───────▶│ id                      │
        │ author_id          │        │ arxiv_id  UNIQUE        │
        │ position           │        │ version, title          │
        └────────────────────┘        │ abstract                │
                                      │ primary_category        │
        ┌────────────────────┐        │ published_at            │
        │ paper_categories   │        │ updated_at              │
        │ paper_id  ─────────┼───────▶│ doi, journal_ref        │
        │ category_id        │        │ comment, pdf_url        │
        │ is_primary         │        │ content_hash            │
        └─────────┬──────────┘        │ first_seen_at           │
                  │                   │ last_ingested_at        │
        ┌─────────▼──────────┐        └───────────┬─────────────┘
        │ categories         │                    │
        │ id, code  UNIQUE   │        ┌───────────▼─────────────┐
        └────────────────────┘        │ paper_embeddings        │
                                      │ paper_id  PK            │
                                      │ embedding  vector(384)  │
                                      │ model, source_hash      │
                                      └─────────────────────────┘
```

**Why join tables rather than array columns.** A paper has many authors and many categories, and
the aggregation API has to answer "top authors by paper count" and "papers per category over time".
With arrays those are string-splitting exercises; with join tables they are `GROUP BY`. Author order
is meaningful, so `paper_authors.position` preserves it, and exactly one `paper_categories` row per
paper carries `is_primary` — a partial unique index makes the database itself refuse a second.

**Two deliberate denormalisations.** `papers.primary_category` duplicates the flagged join row,
making the common filter a single-table scan while the join table keeps the full truth.
`papers.content_hash` is a sha256 of the normalised title and abstract — the cheap "did the text
change" check described above.

**`paper_embeddings` is a separate table**, not a column on `papers`, so that re-embedding or
changing model never rewrites paper rows, and a missing embedding is representable as a missing row
rather than a NULL.

Indexes: `published_at`, `primary_category` and `updated_at` on `papers`; `author_id` and
`category_id` on the join tables, since the aggregations group on those rather than on `paper_id`;
and HNSW on the embedding column.

> The HNSW index is **not** buying speed at this corpus size. At ~1,200 vectors an exact scan is a
> few milliseconds and has perfect recall, against a Gemini call of 500–2000 ms. It is there because
> the corpus will not stay at 1,200, and it costs nothing to establish the pattern now. Stated
> plainly rather than dressed up as a performance necessity.

### Migrations

Alembic, in `migrations/`. The first migration is written by hand rather than autogenerated:
`CREATE EXTENSION IF NOT EXISTS vector` has to run *before* the `vector(384)` column can exist, and
autogenerate knows about neither that nor the HNSW index. The second adds the one-primary-category
index as its own revision rather than by editing the first, because a migration that has run
anywhere is history.

Hand-written migrations and ORM models are two descriptions of one schema, and they drift
silently. `tests/test_migrations.py` migrates an empty database and then asks Alembic's
autogenerate to compare it with the models; any difference — a column, a type, an index that
exists on one side only — fails the build. The models therefore declare every index, HNSW
included. The same module checks that `downgrade base` followed by `upgrade head` works.

`docker compose up` runs a one-shot `migrate` service that brings the schema to head before the API
starts, so a clean checkout needs no manual migration step. The integration tests migrate a
throwaway database from scratch on every run, which is what proves the migration actually works
rather than merely matching the models.

```bash
docker compose run --rm app alembic upgrade head      # manually, if you want
docker compose run --rm app alembic downgrade base    # reverses cleanly
```

## Aggregation API

Start the stack and the API is on `http://localhost:${API_PORT:-8100}`, with interactive docs at
`/docs`.

**Every figure here is computed by Postgres.** The brief requires aggregations be computed in the
database rather than recomputed from the arXiv feed, so each endpoint is a `GROUP BY` — including
the median, which uses `percentile_cont` rather than sorting a list in Python. The emitted SQL for
`authors-per-paper`, for example:

```sql
SELECT CAST(avg(anon_1.n) AS FLOAT),
       CAST(percentile_cont(0.5) WITHIN GROUP (ORDER BY anon_1.n ASC) AS FLOAT)
FROM (SELECT papers.id, count(paper_authors.author_id) AS n
      FROM papers LEFT OUTER JOIN paper_authors ON paper_authors.paper_id = papers.id
      GROUP BY papers.id) AS anon_1
```

### `GET /health`

```bash
curl -s localhost:8100/health
```
```json
{
  "status": "ok",
  "database": "up",
  "papers": 1200,
  "embedded": 1200,
  "awaiting_embedding": 0,
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "version": "0.1.0"
}
```

Returns **503** when the database is unreachable. A 200 carrying `"database": "down"` would be a
health check that never fails. `embedded` counts the papers whose embedding matches their current
text *and* the configured model — the ones retrieval can use — so it drops to zero the moment
`EMBEDDING_MODEL` changes and climbs back as `reindex` runs.

This is the **readiness** check. `GET /livez` is the **liveness** check: it touches no dependency
and says only that the process is serving, so a restart policy built on it never restarts a
healthy process because the database blinked. The image's `HEALTHCHECK` uses `/livez`; Compose
waits on `/health`.

### `GET /stats/top-categories?limit=10`

```bash
curl -s "localhost:8100/stats/top-categories?limit=5"
```
```json
[
  {"code": "cs.AI", "paper_count": 634},
  {"code": "cs.LG", "paper_count": 599},
  {"code": "cs.CL", "paper_count": 310},
  {"code": "cs.CV", "paper_count": 130},
  {"code": "stat.ML", "paper_count": 76}
]
```

### `GET /stats/top-authors?limit=10`

```bash
curl -s "localhost:8100/stats/top-authors?limit=3"
```
```json
[
  {"full_name": "Qi Zhang", "paper_count": 5},
  {"full_name": "Yifan Wang", "paper_count": 5},
  {"full_name": "Christopher Bagdon", "paper_count": 4}
]
```

Counts are only as good as author identity, which arXiv supplies as a display name and nothing
else — see [Known limitations](#known-limitations).

### `GET /stats/authors-per-paper`

```bash
curl -s localhost:8100/stats/authors-per-paper
```
```json
{
  "average": 5.07,
  "median": 4.0,
  "histogram": [
    {"author_count": 1, "papers": 135},
    {"author_count": 2, "papers": 174},
    {"author_count": 3, "papers": 199},
    {"author_count": 4, "papers": 191},
    {"author_count": 5, "papers": 145},
    {"author_count": 6, "papers": 106}
  ]
}
```

Papers with no authors are counted as zero rather than dropped — omitting them would quietly raise
the average.

### `GET /stats/papers-over-time`

| Parameter | Default | Meaning |
|---|---|---|
| `granularity` | `month` | `month` or `year`; anything else is a 422 |
| `category` | — | Restrict to one code, e.g. `cs.AI` |
| `from` / `to` | — | Inclusive date bounds, as UTC dates. `from` later than `to` is a 422 |
| `primary_only` | `false` | Count each paper only under its primary category |

```bash
curl -s "localhost:8100/stats/papers-over-time?granularity=year&category=cs.LG"
```
```json
[
  {"period": "2020-01-01", "category": "cs.LG", "count": 1},
  {"period": "2023-01-01", "category": "cs.LG", "count": 7},
  {"period": "2024-01-01", "category": "cs.LG", "count": 6},
  {"period": "2025-01-01", "category": "cs.LG", "count": 50},
  {"period": "2026-01-01", "category": "cs.LG", "count": 534}
]
```

**A paper is counted under every category it belongs to**, so the series sum to more than the paper
count — five papers produce twelve category-months above. That is the correct reading of "paper
count by category" for a corpus where papers are genuinely multi-category, and it is why
`paper_categories` exists; counting only `papers.primary_category` would make the join table
decorative here. Pass `primary_only=true` for the partition that sums to the paper count.

The current corpus is 1,200 papers across 92 categories, so `top-categories` sums to well over
1,200 — `cs.AI` 634 and `cs.LG` 599 overlap heavily.

**Buckets are UTC, and the query says so.** `date_trunc` on a `timestamptz` truncates in the
database session's time zone, so the obvious query puts a paper published at 23:30 UTC on 31
January into February for any session east of Greenwich — and returns different buckets from two
servers configured differently. The column is converted to UTC before truncating, and the date
bounds are half-open UTC ranges on the bare column, which also keeps them answerable from the
`published_at` index. A test runs the endpoint under three session time zones and expects one
answer.

## RAG: retrieval design and threshold calibration

The pipeline is **retrieve wide → rerank → abstain or answer**. Three stages, not two.

```
question
   │
   ├─ 1. vector recall      bge-small-en-v1.5 · pgvector `<=>` · top 20
   │                        optimises RECALL: the right paper just has to be in the 20
   │
   ├─ 2. cross-encoder      jina-reranker-v1-turbo-en · scores (question, paper) pairs
   │        rerank          optimises PRECISION: reorders, keeps top 5
   │
   └─ 3. abstain or answer  below the threshold → no answer, no LLM call
                            above it → Gemini, grounded in the 5 papers
```

### Why this split

A bi-encoder compares two vectors computed independently; it never sees the question and the
document together. A cross-encoder does, which is what makes it discriminating on a corpus where
every document is an ML paper and everything looks superficially similar.

So the compute goes where it changes the output. The bi-encoder only has to get the right paper
*somewhere* into 20 out of ~1,200 — a recall@20 task on a small single-domain corpus, which a 33M
parameter model handles comfortably. The cross-encoder then does the ordering that actually reaches
the user. Spending the budget the other way round — a large bi-encoder and a weak reranker — is the
same cost in the wrong place.

### What gets embedded

`[cs.LG, cs.AI] Title\n\nAbstract`. Prepending the category codes costs nothing and gives the
encoder topical anchoring. What you embed matters more here than what you embed it with.

**Queries get an explicit prefix.** bge models are asymmetric: a question should be encoded with
`Represent this sentence for searching relevant passages: ` in front of it, passages bare.
fastembed documents `query_embed()` as doing this — but with bge-small-en-v1.5, **`query_embed()`
and `embed()` return byte-identical vectors**, on fastembed 0.8.0 and again on 0.10.0, the locked
version. Verified directly; the prefix is therefore applied in `app/rag/embedder.py` rather than
trusted to the library. Taking the documentation at its word would have silently cost retrieval
quality with nothing in the logs.

**Retrieval only compares vectors from the model in use.** Two encoders can share a column and a
width without sharing a space, so a query from one scored against documents from the other
returns a confident, meaningless ranking. That state is not hypothetical: it is every moment
between changing `EMBEDDING_MODEL` and `reindex` finishing. The vector search filters on the
model name stored with each embedding, so during a migration it sees a shrinking set of correct
vectors instead of a full set of wrong ones.

**Truncation.** bge-small cuts at 512 tokens, and the tokenizer truncates internally — so counting
tokens naively reports zero truncation forever. The counter checks whether the encoding *reached*
the cap. On the current 1,200-paper corpus **7 documents (0.6%) are truncated** and lose their
tail; every `reindex` run reports the count so it stays visible as the corpus grows.

### Abstaining honestly

Two layers, because one is a request and the other is a guarantee:

1. **Before the LLM.** If the best rerank score is below `RAG_MIN_RERANK_SCORE`, the answer is a
   plain "the indexed papers don't cover this", `sources` is empty, and **Gemini is never called**.
   A model that is never asked cannot invent an answer.
2. **Inside the prompt.** Answer only from the numbered context blocks, cite by arXiv id, say so
   when the context does not support an answer. These rules are sent as the model's *system
   instruction*; the abstracts and the question go in the user turn. Both of those are untrusted
   text — an abstract is whatever someone uploaded to arXiv — so the rules are kept where
   retrieved text cannot pose as one of them, and they say outright that context is material,
   not instruction.

The threshold sits on the **rerank score, not cosine similarity**. bge cosine scores are compressed
into a narrow high band where unrelated text still scores well, so any cutoff there is arbitrary.
Cross-encoder logits spread much wider and are centred near zero.

### Calibration

`scripts/calibrate.py` runs five clearly-relevant and five clearly-irrelevant questions through the
real pipeline and prints the top rerank score for each.

```bash
docker compose run --rm app python scripts/calibrate.py
```

| Question | Top score | Verdict |
|---|---:|---|
| How can chain-of-thought monitoring be evaded? | **+0.82** | answer |
| What methods improve reasoning in large language models? | **+0.88** | answer |
| How is reinforcement learning used to train language models? | **+0.90** | answer |
| What work is there on multi-agent systems for research tasks? | **−0.24** | answer |
| How do models route between different internal skills? | **−1.22** | answer |
| What is the price of rice in Dhaka? | −3.43 | abstain |
| Who won the 1994 football world cup? | −4.70 | abstain |
| What is the best recipe for sourdough bread? | −4.25 | abstain |
| How do I replace the brake pads on a Toyota Corolla? | −4.14 | abstain |
| What are the visa requirements for visiting Japan? | −4.59 | abstain |

Measured on the full 1,200-paper corpus. Lowest relevant −1.22, highest irrelevant −3.43,
**margin +2.21**. Threshold **−3.0** — all ten questions land on the correct side.

**The interesting part is that this contradicted the obvious choice.** `sigmoid(0) = 0.5` makes zero
a tempting boundary, and that was the starting value — but at 0.0 the pipeline abstained on three of
five genuinely relevant questions. The measurement moved the threshold; the theory would have left
it wrong. That is the whole reason for running the calibration rather than reasoning about it.

**It was also re-run after the corpus grew**, which is the check that matters. Calibrated first on
5 papers, then again on 1,200. The relevant scores rose (a larger corpus holds genuinely better
matches) and the irrelevant scores rose too (any query finds closer neighbours among 1,200 than
among 5) — the closest irrelevant match moved from −4.48 to −3.43. The margin narrowed from 2.34 to
2.21 but the threshold still separates cleanly.

> That narrowing is the thing to watch. The nearest irrelevant question now sits only 0.43 below the
> cutoff, so a substantially larger or more varied corpus could close the gap. `scripts/calibrate.py`
> re-derives the threshold in one command and prints a suggested value when separation fails; it
> should be re-run whenever the corpus changes materially.

### Does retrieval actually find the right paper?

Calibration answers "does the threshold separate relevant from irrelevant". It does not answer
"when the corpus *does* contain the answer, does retrieval find it" — so that part was measured
separately.

`scripts/golden.py` holds ten questions, each written against one paper known to be the right
answer. The questions deliberately avoid the paper's title words, because a question assembled out
of the title tests string overlap rather than retrieval — CVSS-X is probed with "is there a dataset
for translating spoken English into many other languages?", not "multilingual speech-to-speech
translation corpus". The ten targets span wildlife trajectory forecasting, photonic chip
calibration, Taiwanese Hokkien ASR, satellite CO₂ retrieval and reward hacking, so no two could
plausibly answer each other's question.

```bash
docker compose run --rm app python scripts/golden.py
```

| Metric | Result |
|---|---|
| recall@20 (vector stage) | **1.00** — 10/10 |
| recall@5 (after reranking) | **1.00** — 10/10 |
| MRR before reranking | 0.933 |
| MRR after reranking | 0.850 |

Every known answer survives both stages. The vector recall number is the one that matters most: a
paper the bi-encoder misses is one the cross-encoder never gets to score, so a miss there is
unrecoverable. At 1.00 on this set, the 33M-parameter encoder is doing the job it was chosen for.

**The interesting result is the one that went the wrong way.** MRR *fell* after reranking, 0.933 to
0.850. The vector stage put 9 of 10 targets at rank 1; the cross-encoder demoted three of them to
rank 2, promoting a topically adjacent but wrong paper above each:

| Question | Promoted above the known answer | Margin |
|---|---|---:|
| Speaker-conditioned speech search | *HearInContext* — implicit context in ASR | 0.067 |
| Activations revealing reward gaming | *The Internal Anatomy of Strategic Choice in LLMs* | 1.073 |
| Dataset for English speech → many languages | *Machine Translation between English and Syriac* | 0.028 |

Two of those flips sit inside 0.07 logits, which is noise. But the honest reading is that **this set
does not demonstrate the reranker's value, and slightly argues against it.**

That is a limitation of the measurement rather than a verdict on the design. When the bi-encoder
already ranks the answer first, reranking can only hold or hurt — the set is too easy to separate
the two stages, and a set that could would need hard negatives chosen to defeat semantic
similarity specifically. What the reranker is actually in the pipeline for is the abstain decision:
it emits a logit that separates relevant from irrelevant with a 2.21 margin, which cosine
similarity's compressed 0.6–0.7 band cannot. That is a different job from ordering, and the
calibration table above is the evidence for it. This table is the evidence that retrieval finds the
paper at all.

### `POST /ask`

```bash
curl -s -X POST localhost:8100/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "What is the price of rice in Dhaka?"}'
```
```json
{
  "answer": "The indexed papers don't cover this question. Nothing in the corpus was a close enough match to answer from, so rather than guess: no answer.",
  "sources": [],
  "abstained": true,
  "best_rerank_score": -3.4327
}
```

Abstaining is a **200**, not an error — declining to answer is a correct outcome. `sources` is
empty and no LLM call was made.

| Status | When |
|---|---|
| `200` | Answered, or abstained (`"abstained": true`) |
| `422` | Question missing, shorter than 3 characters once trimmed, or longer than 2,000 |
| `502` | The LLM provider failed or returned nothing usable |
| `503` | `GEMINI_API_KEY` unset; the provider's quota is exhausted (with `Retry-After` when it said how long); or the database is unreachable |
| `504` | The provider did not answer within `GEMINI_TIMEOUT` |

```bash
curl -s -X POST localhost:8100/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How can chain-of-thought monitoring be evaded?"}'
```
```json
{
  "answer": "Chain-of-thought monitoring can be evaded through an attack called \"plan injection,\" where harmful but benign-sounding reasoning is planted in the actor's context to steer it to perform adversarial actions while evading monitors [2609.15989].",
  "sources": [
    {
      "arxiv_id": "2609.15989",
      "title": "Corrupt Plans, Clean Traces: Evading Chain-of-Thought Monitoring with Plan Injection",
      "url": "https://arxiv.org/abs/2609.15989",
      "similarity": 0.7925,
      "rerank_score": 0.823
    },
    {
      "arxiv_id": "2609.18346",
      "title": "Faithful yet Collusive: Why Chain-of-Thought Monitoring Cannot Detect Collusion in LLM Pricing Agents under Oligopolistic Competition",
      "url": "https://arxiv.org/abs/2609.18346",
      "similarity": 0.6701,
      "rerank_score": -0.7466
    },
    {
      "arxiv_id": "2609.19101",
      "title": "Monitoring and Discovering Reward Hacking with Internal Representations during LLM Evaluations",
      "url": "https://arxiv.org/abs/2609.19101",
      "similarity": 0.6484,
      "rerank_score": -1.6014
    },
    {
      "arxiv_id": "2602.03994",
      "title": "Bypassing the Rationale: Causal Auditing of Implicit Reasoning",
      "url": "https://arxiv.org/abs/2602.03994",
      "similarity": 0.6903,
      "rerank_score": -1.9224
    },
    {
      "arxiv_id": "2609.17516",
      "title": "When Should LLMs Abstain? Chain-of-Self-Questioning for Selective Prediction",
      "url": "https://arxiv.org/abs/2609.17516",
      "similarity": 0.6802,
      "rerank_score": -2.0528
    }
  ],
  "abstained": false,
  "best_rerank_score": 0.823
}
```

All five sources clear the −3.0 threshold, so all five reach the prompt. On a 5-paper corpus
only one did and the other four were dropped — the same rule, different outcome, because the
corpus now actually contains related work.

### Choosing the model

`GEMINI_MODEL` defaults to **`gemini-flash-lite-latest`**, and both halves of that are
deliberate.

**An alias, not a pinned version.** The default here was `gemini-2.5-flash` until it began
returning **404** — Google retires named models, and a pinned default quietly rots into a hard
failure for anyone cloning the repo later. An alias tracks whatever is current.

**The lite tier, for quota headroom.** Free-tier quota is per-model, and the premium flash
models cap at **20 requests per day** — exhausted in an afternoon of testing, at which point
`/ask` stops working entirely. Measured across the catalogue:

| Model | Result | Latency | Answer length |
|---|---|---:|---:|
| `gemini-3.8-flash` | 429 — 20/day, exhausted | — | — |
| `gemini-3.5-flash` | ok | 5.8s | 840 chars, multi-claim |
| `gemini-flash-lite-latest` | ok | 0.9s | 255 chars, single claim |
| `gemini-2.5-flash` | **404 — retired** | — | — |

The trade is real and worth stating: the lite model answers in one sentence where
`gemini-3.5-flash` gives a structured breakdown with per-claim citations. Both stay grounded
and cite correctly — the difference is depth, not accuracy. For a system a reviewer should be
able to actually exercise, an answer that works beats a better answer that 429s. Set
`GEMINI_MODEL=gemini-3.5-flash` for richer output if you have quota to spare.

**Only papers that clear the threshold become sources.** Retrieval returns 20 candidates and
reranking keeps 5, but only those clearing the threshold survive into the prompt; the rest are
dropped rather than padded in. The threshold decides which papers are relevant, not merely
whether any are — otherwise `sources` would list papers the reranker had judged irrelevant, and
the prompt would carry four irrelevant abstracts as context.

**The LLM is treated as an unreliable upstream.** Gemini's free tier returns `503 UNAVAILABLE`
("high demand") intermittently — observed repeatedly while building this. Those are retried with
exponential backoff, and a persistent failure surfaces as a **502 naming the cause**
(`gemini is unavailable right now (http 503); try again shortly`) rather than an anonymous 500.

**Every wait is bounded, because this runs inside an HTTP request.** Each attempt has a timeout
(the SDK's default is none), and a timed-out attempt is not retried — that would only triple the
wait. When the provider says how long to back off, that hint is honoured if it fits within
`GEMINI_MAX_RETRY_WAIT`; if it does not ("retry in 3600s"), the request fails immediately as a
503 carrying the hint in `Retry-After`, instead of a worker thread sleeping for an hour on behalf
of a client that left long ago. The provider's raw error text is logged but never returned.

**The database connection is not held across the LLM call.** Retrieval is the only step that
touches Postgres, so it runs in its own short session and returns the connection to the pool
before reranking and generation. Held for the whole request, each slow answer would park a
connection behind the provider, and fifteen of them would drain the pool for `/stats` and
`/health` as well.

Without `GEMINI_API_KEY` this endpoint returns **503** naming the variable. Everything else in the
system — ingestion, storage, aggregation, embedding, reranking, and the abstain path — runs with no
key at all.

## Operability

**One log format, one line per request, an id on every line.** Logs are JSON when not attached to
a terminal. Each request gets an id — the caller's `X-Request-ID` if it sent a well-formed one,
otherwise a fresh one — which is attached to every log line the request produces and returned in
the response header. uvicorn's own loggers are routed through the same formatter, so the process
does not emit two formats.

The id survives failure, which is the case it exists for. An unhandled exception becomes a plain
`500 {"detail": "internal server error"}` that still carries `X-Request-ID`, and the traceback is
logged under the same id. This is why the middleware is written as plain ASGI rather than with
`@app.middleware("http")`: in the decorator form the context is torn down before the error is
logged, so the id goes missing on exactly the requests someone will ask about. An inbound id is
untrusted input that ends up in a header and in every log line, so anything other than a short
token from `[A-Za-z0-9._-]` is ignored.

**Errors mean what their status says.** A database that is unreachable, or a pool with no
connection free, is a `503`: the request was fine and can be retried. A bad statement or a
violated constraint is a bug in this service and stays a `500`, where it gets noticed instead of
hiding behind a status that tells callers and dashboards to try again.

**`/ask` logs where its time went.** One line per question with the outcome and the milliseconds
spent in each stage:

```json
{"time": "2026-12-23T10:08:01+0000", "level": "INFO", "logger": "app.rag.answerer",
 "message": "abstained", "request_id": "e2e-ask-3", "outcome": "abstained", "sources": 0,
 "best_rerank_score": -3.992, "embed_ms": 7.8, "retrieve_ms": 5.9, "rerank_ms": 1074.9}
```

That line is from a real request (an off-topic question, so it abstained and there is no
`llm_ms`). It also shows where the latency of the local stages actually is: the cross-encoder
scoring 20 candidates on CPU, not the vector search.

**Model loading is lazy, and safe under concurrency.** The two ONNX models load on first use,
behind a lock, so two simultaneous first requests load each model once rather than twice.
`RAG_PRELOAD_MODELS=true` moves that cost to startup.

## Development

```bash
uv sync                # create .venv from uv.lock
make check             # ruff, ruff format --check, mypy --strict, lockfile is current
make test              # the whole suite, inside the Compose stack
uvx pre-commit install # optional: run the fast checks before each commit
```

**Dependencies are locked.** `pyproject.toml` states ranges; `uv.lock` pins the exact versions,
with hashes, that the image and CI install (`uv sync --frozen`). This matters more than usual
here, because the code depends on library behaviour the documentation gets wrong — fastembed's
`query_embed()` and the import path of its cross-encoder, both described above. A floating
install is how that kind of thing breaks on a Tuesday with no commit to blame. To change a
dependency, edit `pyproject.toml` and run `make lock`.

**The image is built in stages.** `docker build .` produces the runtime image: locked
dependencies, the application, the two model weights baked in, a non-root user, and no test or
lint tooling. Compose builds the `dev` target from the same file, which adds that tooling,
because the Compose stack is also where the tests run.

**CI** (`.github/workflows/ci.yml`) runs on every push and pull request: lint, format and strict
type-checking; the full test suite against the same `pgvector/pgvector:pg16` image Compose uses;
and a build of the runtime image. Locally, database-backed tests skip when no Postgres is
reachable. In CI that skip is turned into a failure (`REQUIRE_TEST_DATABASE=1`), because a
misconfigured service container would otherwise produce a green build that tested nothing.

## Design decisions

**Why pgvector and not FAISS.** FAISS is faster at scale. At ~1,200 vectors the vector data is a
few megabytes and an exact scan costs single-digit milliseconds, against a Gemini call of
500–2000 ms — so the speed difference is a fraction of a percent of request latency. What FAISS
costs is consistency: it is an index file, not a database, so the paper row and its vector can no
longer update in one transaction, the wipe path has to clear two stores, FAISS has weak delete
support so "refresh the changed papers" degrades toward a full rebuild, and the ingest CLI and the
Uvicorn workers are separate processes each holding their own stale copy. Colocating vectors with
their source rows removes that whole class of bug for no latency I can measure. It also keeps the
door open to hybrid lexical+vector retrieval in a single SQL query.

**Why such a small embedding model.** With a reranker in front, the bi-encoder is no longer doing
the job embedding benchmarks measure. MTEB retrieval scores are essentially nDCG — how well a model
*orders* results — but nothing this model orders ever reaches the user. It only has to get the right
paper somewhere into a candidate set of 20 out of ~1,200, which is recall@20 on a small
single-domain corpus, and every model in this family sits in the high nineties there. The
cross-encoder does the ordering afterwards, reading query and document together. So the compute goes
where it changes the output.

**Why not a scientific model like SPECTER2, given the data is arXiv.** They are trained for the
wrong task. SPECTER2 learns from citation links, which optimises document-to-document similarity:
"find papers like *this paper*". The queries here are natural-language questions — asymmetric
short-query-to-long-document retrieval — and a general model trained on QA pairs beats a scientific
similarity model at that despite the domain mismatch. It would also mean adding PyTorch back to the
image for a likely regression.

**Why a smaller reranker than the obvious choice.** `BAAI/bge-reranker-base` is the stronger model
and would be the default on a server. It is **1.04 GB** in this fastembed build, baked into an image
a reviewer has to pull. `jinaai/jina-reranker-v1-turbo-en` is **0.15 GB**, still a real
cross-encoder reading query and document together, and it separates relevant from irrelevant
questions with a margin of 2.21 on the calibration set. Seven times smaller for a difference this
corpus cannot detect.

**Why `arxiv_id` is the key and not the versioned id.** `2401.12345v1` and `2401.12345v2` are the
same paper. Keying on the versioned string silently breaks idempotency the first time a paper is
revised — which is exactly the case the brief asks to handle.

**Why the abstain threshold sits on the rerank score.** Covered above under calibration: cosine
similarities from bge are compressed into a narrow band where any cutoff is arbitrary, while
cross-encoder logits spread wide enough to separate. And the number was measured, not assumed — the
theoretically-tidy zero boundary turned out to abstain on three of five relevant questions.

## Assumptions and interpretations

Where the brief left room, the interpretation is recorded here rather than chosen silently.

- **HTTPS, not HTTP.** The arXiv docs give the endpoint as `http://export.arxiv.org/api/query`.
  From the development machine the plain-HTTP URL returned an empty body, while HTTPS worked, so
  `ARXIV_API_URL` defaults to `https://export.arxiv.org/api/query`.
- **`search_query` joins categories with a space, not a literal `+`.** The arXiv examples show
  `cat:cs.AI+OR+cat:cs.LG`, where `+` is an already-encoded space. Passing a literal `+` through an
  HTTP client percent-escapes it to `%2B` and silently changes the query, so the client builds
  `cat:cs.AI OR cat:cs.LG` and lets the client encode it.
- **`papers-over-time` counts a paper under every category it belongs to**, so the series sum
  to more than the paper count. The alternative — counting only the primary category — makes
  `paper_categories` decorative for the one endpoint that most needs it. `primary_only=true`
  gives the clean partition for callers who want totals that reconcile.
- **Comments in `.env.example` sit on their own lines.** The file is read both by Docker Compose's
  `env_file` and by python-dotenv, and trailing `# …` on a value line is not portable between them.

## Known limitations

- **Author identity is name-based and therefore approximate.** arXiv gives no author
  identifiers, only display names, so `authors.name_key` is a normalised string. Two different
  people who share a name merge into one row; one person who appears as both `Yann LeCun` and
  `Y. LeCun` splits into two. Author counts in the aggregation API inherit this error. Fixing
  it properly means disambiguation against ORCID or Semantic Scholar, which is well beyond the
  scope here — naming the limitation is the honest option.
- **The parser skips entries it cannot trust rather than failing loudly.** That is the right
  trade for a 100-entry page, but it means a systematic upstream change could quietly reduce
  the harvest. The skip count is logged at WARNING for exactly this reason.
- **Author links are rewritten wholesale on revision.** When a paper changes, its author and
  category join rows are deleted and reinserted rather than diffed. Simpler and correct, but it
  churns rows that did not change; at 1,200 papers that is invisible, at 10 million it would
  not be.
- **Author rows are never garbage-collected.** A revision that drops an author removes the link
  but leaves the author row, since they may appear on other papers. Nothing prunes authors who
  end up on none.
- **`paper_authors` is keyed on `(paper_id, author_id)`**, so a paper legitimately listing the
  same name twice collapses to one row. Real but vanishingly rare, and the alternative is a
  surrogate key that makes every other query worse.
- **A quota wipeout on the configured Gemini model takes `/ask` down.** There is no fallback to
  a second model; the request fails with a 502 naming the quota rather than degrading. Named
  under "what I'd improve" with its implementation.
- **The connection-pool ceiling is per worker process.** At 5 + 10 that is 15 connections each,
  so about six workers saturate a default Postgres. Fine here, a thing to check before scaling.
- **The API has no authentication and no rate limiting.** Compose publishes it on `127.0.0.1`
  only, which is the right exposure for something in that state. `limit` parameters and the
  question length are bounded, but that is the only guard: anyone who can reach `/ask` can
  spend the Gemini quota.
- **`/ask` is synchronous and its worst case is long.** Embedding and reranking run on a worker
  thread, and the Gemini call can take up to `GEMINI_TIMEOUT` per attempt with up to
  `GEMINI_MAX_RETRY_WAIT` between attempts — bounded, but tens of seconds in the worst case,
  with the default 40-thread pool as the ceiling on concurrent questions. There is no streaming
  and no answer cache.
- **The first `/ask` after startup pays for model loading** (about ten seconds) unless
  `RAG_PRELOAD_MODELS=true`.
- **A whole ingest run is held in memory and written in one transaction.** Statements are
  batched, so nothing breaks as the run grows, but at hundreds of thousands of papers the run
  should stream page by page and commit as it goes.
- **`top-authors` inherits the author-identity problem above** — the counts are as approximate
  as the name normalisation is.
- **Retrieval is semantic only, so exact-token queries are weak.** A question naming a specific
  technique or dataset relies on the encoder having a representation for that token, which for
  anything recent it does not. Named first under "what I'd improve", with its implementation.
- **One vector per abstract flattens multi-claim papers.** A paper making three distinct
  contributions gets a single embedding that averages them, so a question about the third one
  matches weakly.
- **The abstain threshold is corpus-dependent.** The current −3.0 was re-derived on the full
  1,200-paper corpus, but the margin narrowed from 2.34 to 2.21 as the corpus grew, so it is
  not a constant of nature — `scripts/calibrate.py` re-derives it in one command and should be
  re-run whenever what is indexed changes materially.
- **The golden set is ten questions, and I wrote both the questions and the labels.** recall@20
  and recall@5 are both 1.00, but that is a sanity floor, not an evaluation suite: ten questions
  is far too few for the third decimal to mean anything, and self-authored labels are not an
  independent relevance judgement. The set is also too easy to say anything about reranking —
  the bi-encoder already ranks 9 of 10 answers first, so the cross-encoder can only hold or hurt,
  and on this set it slightly hurt. Discriminating the two stages needs hard negatives chosen to
  defeat semantic similarity, which these are not.
- **HNSW trades exact recall for speed this corpus does not need.** At ~1,200 vectors an exact
  scan is both fast and perfectly recalled; the index is there for the corpus this will become.
- **Citations are requested, not verified.** The model is told to cite by arXiv id and `sources`
  lists every paper that was in its context, but nothing checks that an id it cites is one it
  was given, or that a listed source was actually used.
- **Abstracts are truncated at 512 tokens** by the embedding model. On the current corpus 7
  documents (0.6%) lose their tail, and every `reindex` run reports the count.

## What I would improve with more time

In the order I would actually do them.

**1. Hybrid lexical + vector retrieval, fused with reciprocal rank fusion.** This is the biggest
real weakness, and it is not the model. Retrieval here is purely semantic, and this corpus is
unusually dense with rare exact tokens — LoRA, RLHF, Mamba, FlashAttention, GRPO, dataset names,
model names, author surnames. A 33M-parameter encoder has no useful representation for a term coined
eighteen months ago; BM25 matches it exactly and instantly. Realistically, "papers about
\<technique\>" is what a reviewer will type first, so it is the failure most likely to be seen.

The fix needs no new dependency and no new container, which is a direct dividend of not having
picked FAISS: a `tsvector` GIN index over title and abstract, ranked with `ts_rank_cd`, fused with
the vector ranking via RRF (`1/(k + rank)`, k≈60), all inside one Postgres query. Roughly a
migration and a forty-line query.

**2. A model fallback chain for `/ask`.** Free-tier quota is per-model, and the premium flash
models cap at **20 requests per day** — exhausted in an afternoon of testing, at which point `/ask`
is down entirely. The fix is small and the failure is already handled halfway: `GEMINI_FALLBACK_MODELS`
as an ordered list, and on a 429 or 404 from the primary, try the next before giving up. That turns
"quota exhausted, the endpoint is dead" into "quota exhausted, slightly terser answer".

Today the degradation stops at a clear error — a 502 naming the quota that was hit and when it
resets — which is honest but not graceful. The same shape would cover a model being retired
mid-deployment, which is not hypothetical: `gemini-2.5-flash` was this project's default until it
started returning 404.

**3. Scale the golden set up, and give it hard negatives.** `scripts/golden.py` exists and reports
recall@20 and recall@5 of 1.00, but ten self-authored questions is a regression check, not an
evaluation. Three things would make it real: a few hundred questions rather than ten, so the
numbers have resolution; labels from someone other than the person who tuned the retriever, since
mine are not an independent judgement; and negatives chosen to be semantically close but factually
wrong, which is the only way the set could say whether the cross-encoder earns its place. Right now
it cannot — the bi-encoder ranks 9 of 10 answers first unaided, and reranking moved MRR down rather
than up. That result should be either reproduced on a harder set or acted on by dropping the
rerank stage for ordering and keeping it solely for the abstain decision.

**4. Chunk full text instead of embedding abstracts only.** One vector per abstract flattens a paper
that makes several distinct claims, and the abstract is a summary rather than the content. Chunking
the PDF body with overlap and storing several vectors per paper would let a question match the
specific section that answers it. The schema already supports this — `paper_embeddings` would gain a
chunk index and lose its one-row-per-paper primary key.

**5. Run the calibration automatically, not just from a script.** The threshold has been re-derived on the
full corpus and it holds, but the margin narrowed from 2.34 to 2.21 as the corpus grew from 5
papers to 1,200 — the closest irrelevant question now sits 0.43 below the cutoff. That trend does
not obviously continue safely. Running `calibrate.py` on a schedule against the live corpus,
failing when separation drops below some margin, would catch a corpus or model change that
quietly breaks abstention. It cannot be an ordinary CI test, because CI has no corpus — which is
also why CI exercises the abstain logic with fake models rather than real scores.

**6. Background reindexing.** Embedding is synchronous inside the `reindex` command. At 1,200 papers
that is seconds; at 100,000 it wants a queue — Celery or arq — so ingestion returns immediately and
embedding proceeds behind it, with the staleness flag already in the schema driving the work.

**7. Auth and rate limiting on `/ask`.** Each call costs a Gemini request. Nothing currently stops a
caller making them in a loop.

**8. Verify citations.** Check every `[arXiv id]` in an answer against the ids that were in the
context, and return as `sources` only the papers actually cited. That turns "the model was asked
to cite" into something the response can be held to.
