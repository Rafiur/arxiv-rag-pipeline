"""SQLAlchemy models.

The join tables are the point of this schema. A paper has many authors in a
meaningful order, and many categories one of which is primary, so `paper_authors`
carries `position` and `paper_categories` carries `is_primary`. Storing either as
an array column would make "top authors by paper count" a string-splitting
exercise instead of a `GROUP BY`.

Two denormalisations are deliberate:

* `papers.primary_category` duplicates the flagged row in `paper_categories`. It
  makes the common filter a single-table scan, and the join table still holds the
  full truth.
* `papers.content_hash` is a sha256 of the normalised title and abstract. Comparing
  it is how re-ingestion decides whether a paper's embedding is stale.

`paper_embeddings` is a separate table rather than a column on `papers` so that
re-embedding, or moving to a different model, never rewrites the paper rows.

Every index the migrations create is declared here too, including the ones
autogenerate cannot write for itself. `tests/test_migrations.py` fails if the two
ever disagree, so the models stay a truthful description of the database.
"""

from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Baked into the vector column type. Changing it requires a migration and a full
# re-embed, so it is settled at 384 (bge-small-en-v1.5).
EMBEDDING_DIM = 384


class Base(DeclarativeBase):
    pass


class Paper(Base):
    __tablename__ = "papers"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    # Version-stripped, e.g. `2401.12345`. The idempotency key: `…v1` and `…v2` are
    # the same paper, so keying on the versioned string would duplicate on revision.
    arxiv_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    abstract: Mapped[str] = mapped_column(Text, nullable=False)
    primary_category: Mapped[str] = mapped_column(Text, nullable=False)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # arXiv's <updated>. Drives change detection, so it is the paper's timestamp,
    # not ours — `last_ingested_at` is ours.
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    doi: Mapped[str | None] = mapped_column(Text)
    journal_ref: Mapped[str | None] = mapped_column(Text)
    comment: Mapped[str | None] = mapped_column(Text)
    pdf_url: Mapped[str | None] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    authors: Mapped[list[PaperAuthor]] = relationship(
        back_populates="paper", cascade="all, delete-orphan", order_by="PaperAuthor.position"
    )
    categories: Mapped[list[PaperCategory]] = relationship(
        back_populates="paper", cascade="all, delete-orphan"
    )
    embedding: Mapped[PaperEmbedding | None] = relationship(
        back_populates="paper", cascade="all, delete-orphan", uselist=False
    )

    __table_args__ = (
        Index("ix_papers_published_at", "published_at"),
        Index("ix_papers_primary_category", "primary_category"),
        Index("ix_papers_updated_at", "updated_at"),
    )


class Author(Base):
    __tablename__ = "authors"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(Text, nullable=False)
    # Normalised by `app.arxiv.parser.author_name_key`: lowercased, punctuation
    # stripped, whitespace collapsed, accents folded. arXiv gives no author
    # identifiers, so this string is the whole of our identity model — see the
    # README's known limitations.
    name_key: Mapped[str] = mapped_column(Text, unique=True, nullable=False)

    papers: Mapped[list[PaperAuthor]] = relationship(back_populates="author")


class Category(Base):
    __tablename__ = "categories"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(Text, unique=True, nullable=False)

    papers: Mapped[list[PaperCategory]] = relationship(back_populates="category")


class PaperAuthor(Base):
    __tablename__ = "paper_authors"

    paper_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True
    )
    author_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("authors.id", ondelete="CASCADE"), primary_key=True
    )
    # Author order carries meaning in this field; first author is not incidental.
    position: Mapped[int] = mapped_column(Integer, nullable=False)

    paper: Mapped[Paper] = relationship(back_populates="authors")
    author: Mapped[Author] = relationship(back_populates="papers")

    # "Top authors by paper count" groups on author_id; the composite primary key
    # only helps lookups that lead with paper_id.
    __table_args__ = (Index("ix_paper_authors_author_id", "author_id"),)


class PaperCategory(Base):
    __tablename__ = "paper_categories"

    paper_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True
    )
    category_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("categories.id", ondelete="CASCADE"), primary_key=True
    )
    is_primary: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    paper: Mapped[Paper] = relationship(back_populates="categories")
    category: Mapped[Category] = relationship(back_populates="papers")

    __table_args__ = (
        Index("ix_paper_categories_category_id", "category_id"),
        # At most one primary category per paper, enforced by the database
        # rather than left as a convention the ingest code happens to follow.
        Index(
            "uq_paper_categories_one_primary",
            "paper_id",
            unique=True,
            postgresql_where=text("is_primary"),
        ),
    )


class PaperEmbedding(Base):
    __tablename__ = "paper_embeddings"

    paper_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True
    )
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    # The `papers.content_hash` this vector was built from. When they diverge the
    # vector is stale and the paper needs re-embedding — which is how re-indexing
    # touches only the papers that actually changed.
    source_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    paper: Mapped[Paper] = relationship(back_populates="embedding")

    __table_args__ = (
        # Cosine ops, because retrieval orders by `<=>`. An index built for a
        # different operator class would simply never be used.
        Index(
            "ix_paper_embeddings_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )
