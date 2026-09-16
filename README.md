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
| arXiv API client — pagination, throttling, retries | done |
| Atom parser and record normalisation | done |
| Relational schema and migrations | pending |
| Idempotent ingestion CLI | pending |
| Aggregation API | pending |
| RAG: embed, retrieve, rerank, answer | pending |

## Architecture

```
                 ┌───────────────────────┐
  arXiv Atom API │  app/arxiv/client.py  │  throttle · retry · paginate
  ──────────────▶│  app/arxiv/parser.py  │  Atom XML ──▶ PaperRecord
                 └───────────┬───────────┘
                             │
                 ┌───────────▼───────────┐
                 │   app/ingest/         │  idempotent upsert on arxiv_id (pending)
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
 │      (pending)    │              │  → answer (pending) │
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
docker compose up -d          # Postgres with pgvector, plus the app image
docker compose ps             # db should report healthy
```

If `8000` or `5432` are already in use on your machine, set `API_PORT` / `DB_PORT` in `.env`
to anything free. They change only what is published on the host.

Check the arXiv client against the live API without touching the database:

```bash
docker compose run --rm app python -m app.ingest.cli probe --pages 2 --page-size 5
```

Ingestion, the aggregation endpoints and `/ask` are documented as their stages land.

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
| `ARXIV_MIN_REQUEST_INTERVAL` | `3.0` | Seconds between requests. arXiv asks for ≥3 |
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

`app/arxiv/client.py` handles transport only. Three behaviours in it are deliberate:

**Throttling.** arXiv asks for no more than one request every three seconds. A monotonic-clock
limiter sleeps the remainder before every request, retries included. The monotonic clock matters:
the wall clock can jump backwards and would then let a burst through.

**Retries that understand arXiv's failure modes.** The API intermittently returns an empty `<feed>`
with HTTP 200, and — observed while building this — signals throttling with a **200 whose body is
the plain text `Rate exceeded.`**, not an error status. "Did the body parse as an Atom feed" is
therefore part of the success check, not just the status code. Transport errors, 5xx and 429 are
retried over three attempts; a 4xx is raised immediately, because a malformed request does not
improve on repetition.

Backoff is split by cause, because arXiv's two failure modes have very different durations. A 5xx
or a dropped connection gets plain exponential backoff (2s, 4s). A throttle response gets a **30s
floor**, or whatever `Retry-After` says when the server sends one: measured against the live API,
a 429 persists well past the documented three-second interval, and a 2s/4s backoff simply burns all
three attempts inside the penalty window.

**Empty is not failure.** A feed still empty after every attempt means end-of-results, which is how
pagination terminates. Pagination advances `start` by the number of entries actually returned
rather than by the number requested, because arXiv sometimes returns fewer.

Ingestion queries with `sortBy=lastUpdatedDate&sortOrder=descending` rather than `submittedDate`,
so that newly *revised* papers resurface alongside newly submitted ones — which is what the
"support updating the dataset" requirement actually needs.

**If you hit sustained 429s**, the endpoint has rate-limited your IP rather than your session, and
it stays that way for a while — a single successful request is not a reliable sign that the limit
has lifted. Waiting several minutes is the only fix; raising `ARXIV_MIN_REQUEST_INTERVAL` above the
documented 3.0 helps avoid entering that state in the first place but does not shorten it.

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

## Database schema

_(pending — lands with the schema stage)_

## Aggregation API

_(pending)_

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
- Retrieval and aggregation are not yet built, so their limitations are not yet knowable. This
  list is filled in as each stage lands rather than written in advance.

## What I would improve with more time

_(pending)_
