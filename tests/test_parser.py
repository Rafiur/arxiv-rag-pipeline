"""Parser tests: a saved real feed for the happy path, synthetic XML for the rest.

The real fixture proves we read what arXiv actually sends. The synthetic feeds cover
the cases arXiv will not produce on request — missing fields, blank optional elements,
error responses, pre-2007 identifiers.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.arxiv.parser import (
    ArxivParseError,
    author_name_key,
    collapse_whitespace,
    content_hash,
    parse_feed,
    parse_timestamp,
    split_arxiv_id,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def sample_feed() -> str:
    return (FIXTURES / "arxiv_sample.xml").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def sample_records(sample_feed):
    return parse_feed(sample_feed)


def build_feed(entries: str) -> str:
    """Wrap entry XML in a minimal but correctly-namespaced Atom feed."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:arxiv="http://arxiv.org/schemas/atom" '
        'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
        "<opensearch:totalResults>1</opensearch:totalResults>"
        f"{entries}</feed>"
    )


ENTRY = """
<entry>
  <id>http://arxiv.org/abs/{id}</id>
  <title>{title}</title>
  <summary>{summary}</summary>
  <published>2024-01-15T10:00:00Z</published>
  <updated>2024-02-20T11:30:00Z</updated>
  <category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>
  <arxiv:primary_category term="cs.LG"/>
  <author><name>Ada Lovelace</name></author>
  {extra}
</entry>
"""


def entry(
    *, id="2401.12345v1", title="A Title", summary="An abstract.", extra=""
) -> str:
    return ENTRY.format(id=id, title=title, summary=summary, extra=extra)


# --- the real feed ----------------------------------------------------------


def test_parses_every_entry_in_the_real_feed(sample_records):
    assert len(sample_records) == 5


def test_first_real_record_is_read_correctly(sample_records):
    record = sample_records[0]

    assert record.arxiv_id == "2609.15989"
    assert record.version == 1
    assert record.title.startswith("Corrupt Plans, Clean Traces")
    assert record.primary_category == "cs.AI"
    assert "cs.AI" in record.categories
    assert record.authors == [
        "Keertana Chidambaram",
        "Andrew Ilyas",
        "Vasilis Syrgkanis",
    ]
    assert record.pdf_url == "https://arxiv.org/pdf/2609.15989v1"
    assert len(record.content_hash) == 64


def test_versions_are_stripped_from_every_real_id(sample_records):
    raw = (FIXTURES / "arxiv_sample.xml").read_text(encoding="utf-8")

    for record in sample_records:
        # The versioned form is what arXiv sent...
        assert f"/abs/{record.arxiv_id}v{record.version}" in raw
        # ...and the stored key is the version-free one.
        assert not record.arxiv_id.endswith(f"v{record.version}")


def test_real_timestamps_are_timezone_aware_utc(sample_records):
    for record in sample_records:
        assert record.published_at.tzinfo is not None
        assert record.updated_at.tzinfo is not None
        assert record.published_at.utcoffset().total_seconds() == 0


def test_absent_optional_fields_are_none_not_empty_string(sample_records):
    # No recent preprint in this fixture carries a DOI or journal reference.
    for record in sample_records:
        assert record.doi is None
        assert record.journal_ref is None


def test_hard_wrapped_abstracts_are_collapsed_to_one_line(sample_records, sample_feed):
    # The fixture must actually contain a wrapped abstract, or this proves nothing.
    raw_summaries = re.findall(r"<summary>(.*?)</summary>", sample_feed, re.S)
    assert any("\n" in s for s in raw_summaries), "fixture has no hard-wrapped abstract"

    for record in sample_records:
        assert "\n" not in record.abstract
        assert "  " not in record.abstract


def test_multiple_categories_are_all_captured(sample_records):
    multi = [r for r in sample_records if len(r.categories) > 1]
    assert multi, "the fixture should contain at least one multi-category paper"
    assert all(r.primary_category in r.categories for r in sample_records)


# --- the legacy feed (older papers, where the optional fields actually live) ---

LEGACY = FIXTURES / "arxiv_legacy.xml"
needs_legacy = pytest.mark.skipif(
    not LEGACY.exists(),
    reason="arxiv_legacy.xml not present; see tests/fixtures/README.md to regenerate",
)


@pytest.fixture(scope="module")
def legacy_records():
    if not LEGACY.exists():
        pytest.skip("arxiv_legacy.xml not present")
    return parse_feed(LEGACY.read_text(encoding="utf-8"))


@needs_legacy
def test_legacy_feed_parses(legacy_records):
    assert legacy_records


@needs_legacy
def test_real_dois_and_journal_refs_are_read_when_present(legacy_records):
    """Recent preprints have neither; published older papers do."""
    with_doi = [r for r in legacy_records if r.doi]
    with_ref = [r for r in legacy_records if r.journal_ref]

    if not with_doi and not with_ref:
        pytest.skip("this sample of older papers happens to carry neither field")

    for record in with_doi:
        assert record.doi.strip() == record.doi
        assert "\n" not in record.doi
    for record in with_ref:
        assert "\n" not in record.journal_ref


@needs_legacy
def test_revised_papers_keep_a_version_free_key(legacy_records):
    revised = [r for r in legacy_records if r.version > 1]

    if not revised:
        pytest.skip("no revised papers in this sample")

    for record in revised:
        assert not record.arxiv_id.endswith(f"v{record.version}")


@needs_legacy
def test_real_pre_2007_identifiers_parse(legacy_records):
    """The oldest cs papers use the `cs/9308101` form, not `2401.12345`.

    Synthetic coverage for this exists too, but these are the genuine article —
    a regex written only for the modern form silently mangles every one of them.
    """
    old_style = [r for r in legacy_records if "/" in r.arxiv_id]
    assert old_style, "expected the oldest papers to use pre-2007 identifiers"

    for record in old_style:
        prefix, _, number = record.arxiv_id.partition("/")
        assert prefix and number.isdigit() and len(number) == 7
        assert "v" not in number


@needs_legacy
def test_real_journal_refs_are_whitespace_normalised(legacy_records):
    """Journal references in the real feed are wrapped across lines."""
    with_ref = [r for r in legacy_records if r.journal_ref]
    assert with_ref, "expected older published papers to carry journal references"

    for record in with_ref:
        assert "\n" not in record.journal_ref
        assert "  " not in record.journal_ref


@needs_legacy
def test_real_comments_are_whitespace_normalised(legacy_records):
    with_comment = [r for r in legacy_records if r.comment]
    assert with_comment

    for record in with_comment:
        assert "\n" not in record.comment
        assert record.comment == record.comment.strip()


# --- identifiers ------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://arxiv.org/abs/2401.12345v1", ("2401.12345", 1)),
        ("http://arxiv.org/abs/2401.12345v23", ("2401.12345", 23)),
        ("http://arxiv.org/abs/2401.1234v2", ("2401.1234", 2)),
        ("2401.12345v7", ("2401.12345", 7)),
        # Pre-2007 identifiers: a revised 2004 paper still shows up in a
        # lastUpdatedDate-sorted cs.LG query.
        ("http://arxiv.org/abs/cs.LG/0001001v2", ("cs.LG/0001001", 2)),
        ("http://arxiv.org/abs/math-ph/0203001v1", ("math-ph/0203001", 1)),
        # No version suffix at all defaults to v1.
        ("http://arxiv.org/abs/2401.12345", ("2401.12345", 1)),
    ],
)
def test_split_arxiv_id(raw, expected):
    assert split_arxiv_id(raw) == expected


def test_split_arxiv_id_rejects_nonsense():
    with pytest.raises(ValueError, match="unrecognised"):
        split_arxiv_id("http://example.com/not-a-paper")


def test_old_style_identifier_survives_a_full_parse():
    records = parse_feed(build_feed(entry(id="cs.LG/0001001v2")))

    assert records[0].arxiv_id == "cs.LG/0001001"
    assert records[0].version == 2


# --- normalisation ----------------------------------------------------------


def test_collapse_whitespace_folds_wrapping_and_indentation():
    assert collapse_whitespace("  a\n    b\t\tc \n") == "a b c"


def test_wrapped_title_and_abstract_are_normalised():
    records = parse_feed(
        build_feed(
            entry(
                title="A Very\n    Long\n    Title",
                summary="First line\n  second line\n\n  third.",
            )
        )
    )

    assert records[0].title == "A Very Long Title"
    assert records[0].abstract == "First line second line third."


def test_parse_timestamp_returns_utc():
    parsed = parse_timestamp("2024-01-15T10:00:00Z")

    assert parsed == datetime(2024, 1, 15, 10, 0, tzinfo=UTC)
    assert parsed.tzinfo is not None


# --- optional fields --------------------------------------------------------


def test_present_optional_fields_are_read():
    records = parse_feed(
        build_feed(
            entry(
                extra=(
                    "<arxiv:doi>10.1000/xyz123</arxiv:doi>"
                    "<arxiv:journal_ref>J. Mach. Learn. 1 (2024) 1-10</arxiv:journal_ref>"
                    "<arxiv:comment>12 pages,\n  4 figures</arxiv:comment>"
                    '<link href="https://arxiv.org/pdf/2401.12345v1" rel="related" '
                    'type="application/pdf"/>'
                )
            )
        )
    )
    record = records[0]

    assert record.doi == "10.1000/xyz123"
    assert record.journal_ref == "J. Mach. Learn. 1 (2024) 1-10"
    assert record.comment == "12 pages, 4 figures"
    assert record.pdf_url == "https://arxiv.org/pdf/2401.12345v1"


def test_blank_optional_elements_become_none_not_empty_string():
    records = parse_feed(
        build_feed(
            entry(extra="<arxiv:doi></arxiv:doi><arxiv:journal_ref>   </arxiv:journal_ref>")
        )
    )
    record = records[0]

    assert record.doi is None
    assert record.journal_ref is None
    assert record.comment is None
    assert record.pdf_url is None


# --- robustness -------------------------------------------------------------


def test_entry_missing_a_required_field_is_skipped_but_siblings_survive():
    broken = "<entry><id>http://arxiv.org/abs/2401.99999v1</id></entry>"
    records = parse_feed(build_feed(entry() + broken + entry(id="2401.11111v1")))

    assert [r.arxiv_id for r in records] == ["2401.12345", "2401.11111"]


def test_entry_with_an_unparseable_id_is_skipped():
    broken = entry(id="not-an-arxiv-id")
    records = parse_feed(build_feed(broken + entry()))

    assert [r.arxiv_id for r in records] == ["2401.12345"]


def test_entry_with_an_unreadable_timestamp_is_skipped():
    bad = """
    <entry>
      <id>http://arxiv.org/abs/2401.55555v1</id>
      <title>T</title><summary>S</summary>
      <published>not-a-date</published><updated>2024-01-01T00:00:00Z</updated>
      <category term="cs.LG"/>
    </entry>
    """
    records = parse_feed(build_feed(bad + entry()))

    assert [r.arxiv_id for r in records] == ["2401.12345"]


def test_arxiv_error_feed_yields_no_records():
    """arXiv dresses query errors up as a normal one-entry feed."""
    error = """
    <entry>
      <id>http://arxiv.org/api/errors#incorrect_id_format_for_abc</id>
      <title>Error</title>
      <summary>incorrect id format for abc</summary>
      <published>2024-01-01T00:00:00Z</published>
      <updated>2024-01-01T00:00:00Z</updated>
    </entry>
    """

    assert parse_feed(build_feed(error)) == []


def test_entry_with_no_category_is_skipped():
    bad = """
    <entry>
      <id>http://arxiv.org/abs/2401.77777v1</id>
      <title>T</title><summary>S</summary>
      <published>2024-01-01T00:00:00Z</published><updated>2024-01-01T00:00:00Z</updated>
    </entry>
    """

    assert parse_feed(build_feed(bad)) == []


def test_empty_feed_parses_to_no_records():
    assert parse_feed(build_feed("")) == []


def test_malformed_xml_raises():
    with pytest.raises(ArxivParseError, match="not valid XML"):
        parse_feed("<feed><entry>unclosed")


def test_primary_category_missing_falls_back_to_first_category():
    bad = """
    <entry>
      <id>http://arxiv.org/abs/2401.88888v1</id>
      <title>T</title><summary>S</summary>
      <published>2024-01-01T00:00:00Z</published><updated>2024-01-01T00:00:00Z</updated>
      <category term="stat.ML"/><category term="cs.LG"/>
    </entry>
    """
    records = parse_feed(build_feed(bad))

    assert records[0].primary_category == "stat.ML"
    assert records[0].categories == ["stat.ML", "cs.LG"]


# --- content hash -----------------------------------------------------------


def test_content_hash_is_stable_across_reparses(sample_feed):
    first = parse_feed(sample_feed)
    second = parse_feed(sample_feed)

    assert [r.content_hash for r in first] == [r.content_hash for r in second]


def test_content_hash_changes_when_the_text_changes():
    assert content_hash("Title", "Abstract") != content_hash("Title", "Abstract v2")
    assert content_hash("Title", "Abstract") != content_hash("Other", "Abstract")


def test_content_hash_ignores_pure_rewrapping():
    """A re-wrapped abstract must not read as a content change and force a re-embed."""
    assert content_hash("A Title", "one two three") == content_hash(
        "A\n  Title", "one\n  two\n\tthree"
    )


def test_content_hash_separates_title_from_abstract():
    """Concatenating without a separator would collide these two."""
    assert content_hash("ab", "c") != content_hash("a", "bc")


# --- author identity --------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["Y. LeCun", "Y.  LeCun", "y lecun", "Y. LeCun ", "Y.LeCun"],
)
def test_author_name_key_collapses_spelling_variants(name):
    assert author_name_key(name) == "y lecun"


def test_author_name_key_folds_accents():
    """arXiv is inconsistent about accents for the same person."""
    assert author_name_key("Gábor Melis") == author_name_key("Gabor Melis") == "gabor melis"
    assert author_name_key("Jürgen Schmidhuber") == "jurgen schmidhuber"


def test_author_name_key_keeps_genuinely_different_people_apart():
    assert author_name_key("Y. LeCun") != author_name_key("J. LeCun")


def test_author_order_is_preserved():
    records = parse_feed(
        build_feed(
            entry(
                extra="<author><name>Second Author</name></author>"
                "<author><name>Third Author</name></author>"
            )
        )
    )

    assert records[0].authors == ["Ada Lovelace", "Second Author", "Third Author"]


# --- the seam with session 1 ------------------------------------------------


def test_client_feed_page_output_feeds_straight_into_the_parser(sample_feed):
    """`FeedPage.raw_xml` is exactly what `parse_feed` expects — no glue in between."""
    from app.arxiv.client import FeedPage

    page = FeedPage(raw_xml=sample_feed, total_results=463510, entry_count=5, start=0)
    records = parse_feed(page.raw_xml)

    assert len(records) == page.entry_count
