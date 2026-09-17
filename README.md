# arxiv-rag-pipeline

Pulls papers from the live [arXiv API](https://info.arxiv.org/help/api/index.html), normalises them
into a relational schema, serves aggregations computed in the database, and answers free-text
questions about the corpus with retrieval-augmented generation.

**The only credential the system needs is `GEMINI_API_KEY`, and only for `POST /ask`.** Ingestion,
storage, aggregation, embedding and reranking all run with no key at all.

## Status

Built incrementally, one stage per commit. Sections below marked _(pending)_ land with the stage
that makes them true rather than being written ahead of the code.

| Stage | Status |
|---|---|
| Project scaffold and tooling | done |
| Docker Compose: Postgres + pgvector, app image | done |
| arXiv API client — pagination, throttling, 429 backoff, disk cache | done |
| Atom parser and record normalisation | done |
| Relational schema and migrations | done |
| Idempotent ingestion CLI | done |
| Aggregation API | done |
| RAG: embed, retrieve, rerank, answer | pending |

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
 │  GET /health      │              │  → answer (pending) │
 └───────────────────┘              └─────────────────────┘
```

One container is both the relational store and the vector store. See
[Design decisions](#design-decisions) for why that is pgvector and not FAISS.

## Prerequisites

- Docker and Docker Compose v2
- A Gemini API key, for `POST /ask` only

## Quickstart

```bash
cp .env.example .env          # edit POSTGRES_PASSWORD and DATABASE_URL to match
docker compose up -d          # Postgres + pgvector, migrations, then the API
docker compose ps             # db healthy, migrate exited 0
```

`up` runs a one-shot `migrate` service before the API starts, so the schema is in place with
no manual step.

If `8000` or `5432` are already in use on your machine, set `API_PORT` / `DB_PORT` in `.env`
to anything free. They change only what is published on the host.

Check the arXiv client against the live API without touching the database:

```bash
docker compose run --rm app python -m app.ingest.cli probe --pages 2 --page-size 5
```

Pages fetched this way are cached under `data/raw/`, so running it again costs no upstream
requests. Add `--refresh` to force a live fetch.

The aggregation endpoints are documented under [Aggregation API](#aggregation-api); `/ask`
lands with the RAG stage.

### Running the tests

```bash
docker compose run --rm app pytest -q
```

Unit tests need neither Docker nor network — the arXiv client is driven through
`httpx.MockTransport` with an injected clock, so throttling and backoff are asserted rather than
waited out. Database-backed tests are marked `integration`.

To run them outside Docker you need Python 3.12 or newer:

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
```

## Environment variables

Every variable lives in `.env.example`; copy it to `.env` and fill in. `.env` is gitignored and
must never be committed.

| Variable | Default | Purpose |
|---|---|---|
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | `arxiv` / `change-me` / `arxiv` | Credentials for the `db` container |
| `DATABASE_URL` | `postgresql+psycopg://arxiv:change-me@db:5432/arxiv` | SQLAlchemy URL; must match the three above |
| `ARXIV_CATEGORIES` | `cs.AI,cs.LG,cs.CL` | Comma-separated; becomes `cat:cs.AI OR cat:cs.LG OR …` |
| `ARXIV_TARGET_COUNT` | `1200` | How many papers a full ingest aims for |
| `ARXIV_PAGE_SIZE` | `100` | Entries per request; arXiv's own ceiling is higher but 100 is polite |
| `ARXIV_MIN_REQUEST_INTERVAL` | `5.0` | Seconds between requests. arXiv documents ≥3; we use 5 — see below |
| `ARXIV_MAX_RETRIES` | `5` | Total attempts per page, first try included |
| `ARXIV_BACKOFF_BASE_SECONDS` | `30` | Throttle backoff start; doubles each attempt. Ignored when `Retry-After` is sent |
| `ARXIV_RAW_CACHE_DIR` | `data/raw` | Raw feed pages cached here so re-runs cost no upstream requests |
| `ARXIV_CONTACT_EMAIL` | _(unset)_ | Optional; appended to the `User-Agent` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed model, 384-dim, ONNX, CPU |
| `EMBEDDING_DIM` | `384` | Must match the `vector(N)` column; changing it needs a migration |
| `RERANK_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder used to rerank vector candidates |
| `GEMINI_API_KEY` | _(unset)_ | Required only for `POST /ask` |
| `GEMINI_MODEL` | `gemini-2.5-flash` | |
| `RAG_CANDIDATE_K` | `20` | Candidates pulled by vector search before reranking |
| `RAG_TOP_K` | `5` | Documents that survive reranking and enter the prompt |
| `RAG_MIN_RERANK_SCORE` | `0.0` | Abstain below this. Calibrated, not guessed — see the RAG section |
| `LOG_LEVEL` | `INFO` | |
| `API_PORT` / `DB_PORT` | `8000` / `5432` | Host ports Compose publishes on. Change them if those ports are taken; nothing inside the Docker network uses them |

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

`data/` is gitignored. Delete it to force a full refetch.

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
docker compose up -d                                    # db migrated automatically
docker compose run --rm app python -m app.ingest.cli ingest
docker compose run --rm app python -m app.ingest.cli status
```

| Command | What it does |
|---|---|
| `ingest [--target N] [--page-size N] [--start N] [--refresh]` | Fetch, parse and upsert. Safe to re-run |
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
paper carries `is_primary`.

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
autogenerate knows about neither that nor the HNSW index.

`docker compose up` runs a one-shot `migrate` service that brings the schema to head before the API
starts, so a clean checkout needs no manual migration step. The integration tests migrate a
throwaway database from scratch on every run, which is what proves the migration actually works
rather than merely matching the models.

```bash
docker compose run --rm app alembic upgrade head      # manually, if you want
docker compose run --rm app alembic downgrade base    # reverses cleanly
```

## Aggregation API

Start the stack and the API is on `http://localhost:${API_PORT:-8000}`, with interactive docs at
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
curl -s localhost:8000/health
```
```json
{
  "status": "ok",
  "database": "up",
  "papers": 5,
  "embedded": 0,
  "awaiting_embedding": 5,
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "version": "0.1.0"
}
```

Returns **503** when the database is unreachable. A 200 carrying `"database": "down"` would be a
health check that never fails.

### `GET /stats/top-categories?limit=10`

```bash
curl -s "localhost:8000/stats/top-categories?limit=5"
```
```json
[
  {"code": "cs.LG", "paper_count": 4},
  {"code": "cs.AI", "paper_count": 3},
  {"code": "cs.CL", "paper_count": 3},
  {"code": "cs.CV", "paper_count": 1},
  {"code": "math.OC", "paper_count": 1}
]
```

### `GET /stats/top-authors?limit=10`

```bash
curl -s "localhost:8000/stats/top-authors?limit=3"
```
```json
[
  {"full_name": "Andrew Ilyas", "paper_count": 1},
  {"full_name": "David P. Woodruff", "paper_count": 1},
  {"full_name": "Haomin Zheng", "paper_count": 1}
]
```

Counts are only as good as author identity, which arXiv supplies as a display name and nothing
else — see [Known limitations](#known-limitations).

### `GET /stats/authors-per-paper`

```bash
curl -s localhost:8000/stats/authors-per-paper
```
```json
{
  "average": 4.6,
  "median": 5.0,
  "histogram": [
    {"author_count": 3, "papers": 1},
    {"author_count": 4, "papers": 1},
    {"author_count": 5, "papers": 2},
    {"author_count": 6, "papers": 1}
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
| `from` / `to` | — | Inclusive date bounds |
| `primary_only` | `false` | Count each paper only under its primary category |

```bash
curl -s "localhost:8000/stats/papers-over-time?granularity=month&category=cs.LG"
```
```json
[
  {"period": "2026-09-01", "category": "cs.LG", "count": 4}
]
```

**A paper is counted under every category it belongs to**, so the series sum to more than the paper
count — five papers produce twelve category-months above. That is the correct reading of "paper
count by category" for a corpus where papers are genuinely multi-category, and it is why
`paper_categories` exists; counting only `papers.primary_category` would make the join table
decorative here. Pass `primary_only=true` for the partition that sums to the paper count.

## RAG: retrieval design and threshold calibration

_(pending)_

## Design decisions

_(pending — pgvector vs FAISS, embedding model size, why rerank at all)_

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

_(grows as stages land)_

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
- **The API has no authentication and no rate limiting.** Fine for an assessment running on
  localhost; not something to expose. `limit` parameters are bounded so a caller cannot ask
  for an unbounded scan, but that is the only guard.
- **`top-authors` inherits the author-identity problem above** — the counts are as approximate
  as the name normalisation is.
- Retrieval is not yet built, so its limitations are not yet knowable. This list is filled in
  as each stage lands rather than written in advance.

## What I would improve with more time

_(pending)_
