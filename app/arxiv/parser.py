"""Atom feed -> `PaperRecord`.

A pure function over a string: no network, no database, no clock. That is what
lets the whole thing be tested against a saved fixture, and it is why
`app/arxiv/client.py` hands over `raw_xml` untouched rather than parsing as it
fetches.

The normalisation rules here are small but each one exists because the naive
version is wrong:

* **Version stripping.** `2401.12345v1` and `2401.12345v2` are the same paper.
  Keying on the versioned string breaks idempotency the first time a paper is
  revised, which is precisely the case re-ingestion exists to handle.
* **Whitespace collapsing.** Abstracts arrive hard-wrapped with leading indentation.
* **Absent is `None`, not `""`.** Most papers have no DOI or journal reference.
* **`content_hash` is computed after normalisation**, so a paper whose only change
  is line wrapping is not mistaken for one whose text actually changed.

One malformed entry must never cost a page of a hundred: entries missing required
fields are skipped with a warning, and only genuinely unparseable XML raises.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import UTC, datetime

logger = logging.getLogger(__name__)

ATOM_NS = "http://www.w3.org/2005/Atom"
ARXIV_NS = "http://arxiv.org/schemas/atom"

_ENTRY = f"{{{ATOM_NS}}}entry"
_ID = f"{{{ATOM_NS}}}id"
_TITLE = f"{{{ATOM_NS}}}title"
_SUMMARY = f"{{{ATOM_NS}}}summary"
_PUBLISHED = f"{{{ATOM_NS}}}published"
_UPDATED = f"{{{ATOM_NS}}}updated"
_AUTHOR = f"{{{ATOM_NS}}}author"
_NAME = f"{{{ATOM_NS}}}name"
_CATEGORY = f"{{{ATOM_NS}}}category"
_LINK = f"{{{ATOM_NS}}}link"

_PRIMARY_CATEGORY = f"{{{ARXIV_NS}}}primary_category"
_DOI = f"{{{ARXIV_NS}}}doi"
_JOURNAL_REF = f"{{{ARXIV_NS}}}journal_ref"
_COMMENT = f"{{{ARXIV_NS}}}comment"

# Two identifier shapes coexist on arXiv, and sorting by last-updated date means a
# revised pre-2007 paper can turn up in a modern category query:
#   http://arxiv.org/abs/2401.12345v2   (current)
#   http://arxiv.org/abs/cs.LG/0001001v1 (pre-2007, category-prefixed)
_ARXIV_ID_RE = re.compile(
    r"""
    (?:^|/abs/)                       # start, or the /abs/ path segment
    (?P<id>
        \d{4}\.\d{4,5}                # 2401.12345
        |
        [a-z-]+(?:\.[A-Z]{2})?/\d{7}  # cs.LG/0001001, math-ph/0203001
    )
    (?:v(?P<version>\d+))?$
    """,
    re.VERBOSE,
)

# arXiv reports query errors as a perfectly well-formed feed holding one entry.
_ERROR_ID_MARKER = "arxiv.org/api/errors"

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_RE = re.compile(r"[^\w\s]", re.UNICODE)


class ArxivParseError(ValueError):
    """The document could not be read as an Atom feed at all."""


@dataclass(frozen=True)
class PaperRecord:
    """One normalised paper, ready for the storage layer to upsert."""

    arxiv_id: str
    version: int
    title: str
    abstract: str
    primary_category: str
    categories: list[str]
    authors: list[str]
    published_at: datetime
    updated_at: datetime
    doi: str | None
    journal_ref: str | None
    comment: str | None
    pdf_url: str | None
    content_hash: str


# --- text normalisation (also used by the storage layer) --------------------


def collapse_whitespace(text: str) -> str:
    """Fold every run of whitespace into a single space and strip the ends."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def author_name_key(full_name: str) -> str:
    """A comparison key for author identity.

    Lowercased, punctuation removed, whitespace collapsed, so `Y. LeCun`,
    `Y.  LeCun` and `y lecun` all collapse together. Accents are folded too,
    since arXiv is inconsistent about them for the same person.

    This is deliberately crude, and the README says so: author identity from
    arXiv is name-based only, so two people sharing a name merge into one row
    and one person spelled two ways splits into two.
    """
    folded = unicodedata.normalize("NFKD", full_name)
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return collapse_whitespace(_PUNCTUATION_RE.sub(" ", folded)).lower()


def content_hash(title: str, abstract: str) -> str:
    """sha256 over the normalised text — the cheap "did the wording change" check.

    Computed from already-collapsed text so that a pure re-wrapping of an abstract
    does not read as a content change and trigger a needless re-embed.
    """
    digest = hashlib.sha256()
    digest.update(collapse_whitespace(title).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(collapse_whitespace(abstract).encode("utf-8"))
    return digest.hexdigest()


def split_arxiv_id(raw_id: str) -> tuple[str, int]:
    """`http://arxiv.org/abs/2401.12345v2` -> `("2401.12345", 2)`.

    The version defaults to 1 when the identifier carries none.
    """
    match = _ARXIV_ID_RE.search(raw_id.strip())
    if match is None:
        raise ValueError(f"unrecognised arXiv identifier: {raw_id!r}")
    version = match.group("version")
    return match.group("id"), int(version) if version else 1


def parse_timestamp(value: str) -> datetime:
    """arXiv's ISO-8601 `…Z` timestamps as timezone-aware UTC datetimes.

    They land in `timestamptz` columns, so a naive datetime would be silently
    reinterpreted in whatever the server's timezone happens to be.
    """
    text = value.strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


# --- feed parsing -----------------------------------------------------------


def parse_feed(xml: str) -> list[PaperRecord]:
    """Parse every usable entry in an Atom feed.

    Unreadable entries are skipped and logged; only unreadable *XML* raises.
    """
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ArxivParseError(f"response is not valid XML: {exc}") from exc

    records: list[PaperRecord] = []
    skipped = 0
    for entry in root.findall(_ENTRY):
        record = _parse_entry(entry)
        if record is None:
            skipped += 1
            continue
        records.append(record)

    if skipped:
        logger.warning("skipped %d unusable entr%s", skipped, "y" if skipped == 1 else "ies")
    return records


def _parse_entry(entry: ET.Element) -> PaperRecord | None:
    """One `<entry>` to a record, or `None` if it cannot be trusted."""
    raw_id = _text(entry.find(_ID))
    if raw_id is None:
        logger.warning("entry has no <id>; skipping")
        return None

    if _ERROR_ID_MARKER in raw_id:
        # Not a paper: arXiv dresses query errors up as a one-entry feed.
        logger.warning("feed carries an arXiv error entry (%s); skipping", raw_id)
        return None

    try:
        arxiv_id, version = split_arxiv_id(raw_id)
    except ValueError as exc:
        logger.warning("%s; skipping", exc)
        return None

    title = _text(entry.find(_TITLE))
    abstract = _text(entry.find(_SUMMARY))
    published = _text(entry.find(_PUBLISHED))
    updated = _text(entry.find(_UPDATED))

    if title is None or abstract is None or published is None or updated is None:
        missing = [
            name
            for name, value in (
                ("title", title),
                ("summary", abstract),
                ("published", published),
                ("updated", updated),
            )
            if value is None
        ]
        logger.warning("entry %s is missing %s; skipping", arxiv_id, ", ".join(missing))
        return None

    try:
        published_at = parse_timestamp(published)
        updated_at = parse_timestamp(updated)
    except ValueError as exc:
        logger.warning("entry %s has an unreadable timestamp (%s); skipping", arxiv_id, exc)
        return None

    categories = _categories(entry)
    primary_category = _primary_category(entry, categories)
    if primary_category is None:
        logger.warning("entry %s has no category at all; skipping", arxiv_id)
        return None

    # The namespaced primary category is authoritative, but it is a separate element
    # from the <category> list and nothing guarantees the feed lists it there too.
    if primary_category not in categories:
        categories.insert(0, primary_category)

    clean_title = collapse_whitespace(title)
    clean_abstract = collapse_whitespace(abstract)

    return PaperRecord(
        arxiv_id=arxiv_id,
        version=version,
        title=clean_title,
        abstract=clean_abstract,
        primary_category=primary_category,
        categories=categories,
        authors=_authors(entry),
        published_at=published_at,
        updated_at=updated_at,
        doi=_optional_text(entry.find(_DOI)),
        journal_ref=_optional_text(entry.find(_JOURNAL_REF)),
        comment=_optional_text(entry.find(_COMMENT)),
        pdf_url=_pdf_url(entry),
        content_hash=content_hash(clean_title, clean_abstract),
    )


def _text(element: ET.Element | None) -> str | None:
    """Element text, or `None` when the element is absent or empty."""
    if element is None or element.text is None:
        return None
    return element.text if element.text.strip() else None


def _optional_text(element: ET.Element | None) -> str | None:
    """An optional field: absent *and* blank both mean `None`, never `""`."""
    text = _text(element)
    return collapse_whitespace(text) if text is not None else None


def _authors(entry: ET.Element) -> list[str]:
    """Author names in source order — arXiv lists them by contribution order."""
    names = []
    for author in entry.findall(_AUTHOR):
        name = _text(author.find(_NAME))
        if name is not None:
            names.append(collapse_whitespace(name))
    return names


def _categories(entry: ET.Element) -> list[str]:
    """Every category term, de-duplicated, first occurrence winning."""
    seen: dict[str, None] = {}
    for category in entry.findall(_CATEGORY):
        term = (category.get("term") or "").strip()
        if term:
            seen.setdefault(term, None)
    return list(seen)


def _primary_category(entry: ET.Element, categories: list[str]) -> str | None:
    """The namespaced primary category, falling back to the first plain one."""
    element = entry.find(_PRIMARY_CATEGORY)
    if element is not None:
        term = (element.get("term") or "").strip()
        if term:
            return term
    return categories[0] if categories else None


def _pdf_url(entry: ET.Element) -> str | None:
    for link in entry.findall(_LINK):
        if link.get("type") == "application/pdf":
            href = (link.get("href") or "").strip()
            if href:
                return href
    return None
