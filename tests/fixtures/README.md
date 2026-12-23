# Test fixtures

Real responses from `export.arxiv.org`, saved so the parser can be tested with no network.

## `arxiv_sample.xml`

Five recent entries from the configured categories — the happy path, exactly as ingestion sees it.
Regenerate with the project's own CLI:

```bash
docker compose run --name fixture-pull app arxiv-pipeline probe \
    --pages 1 --page-size 25 --out /tmp/arxiv_sample.xml
docker cp fixture-pull:/tmp/arxiv_sample.xml tests/fixtures/arxiv_sample.xml
docker rm fixture-pull
```

(`tests/` is mounted read-only in the container, so the page is written inside it and copied
out, which works whatever user id the host runs as.)

Note that `test_parser.py` asserts on specific values from this file (arXiv ids, author names,
entry count), so regenerating it means updating those expectations.

## `arxiv_legacy.xml`

The *oldest* papers in the same categories. Recent preprints almost never carry `arxiv:doi`,
`arxiv:journal_ref` or `arxiv:affiliation`, and are nearly all `v1` — published older papers are
where those fields and higher version numbers actually appear.

This needs `sortBy=submittedDate&sortOrder=ascending`, which the client does not expose: ingestion
has no use for it, and adding a knob to production code for a one-off fixture pull is speculative
generality. Fetched directly instead:

```bash
curl -sS -A "arxiv-rag-pipeline/0.1.0 (fixture generation)" \
  -o tests/fixtures/arxiv_legacy.xml \
  "https://export.arxiv.org/api/query?search_query=cat%3Acs.AI%20OR%20cat%3Acs.LG%20OR%20cat%3Acs.CL&start=0&max_results=25&sortBy=submittedDate&sortOrder=ascending"
```

What the current copy actually contains (25 entries, the oldest cs papers, from 1993):

| Field | Coverage |
|---|---|
| pre-2007 identifiers (`cs/9308101`) | **25 of 25** — every one |
| `version > 1` | 4 |
| `arxiv:journal_ref` | 16 |
| `arxiv:comment` | 25 |
| `arxiv:doi` | **0** |

So the DOI path is the one thing this fixture cannot exercise — arXiv's `doi` element is only
populated when authors supply it, and these papers predate the practice. DOI parsing is covered
by synthetic XML in `test_parser.py` instead.

If this file is absent, the tests that depend on it skip rather than fail — arXiv rate-limits
`/api/query` by IP and the block can last hours. The pathological cases (missing fields, blank
elements, error feeds) are covered by synthetic XML built inline in `test_parser.py`, which needs
no network at all.
