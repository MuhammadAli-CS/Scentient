"""Postgres catalogue: schema, session factory and conversion to the DataFrame the ML code expects."""

from collections.abc import Iterator

import pandas as pd
from sqlalchemy import Float, Index, Integer, String, Text, create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class Perfume(Base):
    __tablename__ = "perfumes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    url: Mapped[str] = mapped_column(Text, unique=True)
    slug: Mapped[str] = mapped_column(Text)  # e.g. "baccarat-rouge-540"
    brand: Mapped[str] = mapped_column(Text)  # e.g. "maison-francis-kurkdjian"
    brand_search: Mapped[str] = mapped_column(Text)  # lowercase with spaces, for house filtering
    country: Mapped[str | None] = mapped_column(Text, nullable=True)
    gender: Mapped[str] = mapped_column(String(16))  # women | men | unisex
    rating_value: Mapped[float] = mapped_column(Float)
    rating_count: Mapped[int] = mapped_column(Integer)
    year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    top_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    middle_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    base_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes_all: Mapped[str] = mapped_column(Text)  # lowercase concatenation, for note filtering
    perfumer1: Mapped[str | None] = mapped_column(Text, nullable=True)
    perfumer2: Mapped[str | None] = mapped_column(Text, nullable=True)
    accord1: Mapped[str | None] = mapped_column(Text, nullable=True)
    accord2: Mapped[str | None] = mapped_column(Text, nullable=True)
    accord3: Mapped[str | None] = mapped_column(Text, nullable=True)
    accord4: Mapped[str | None] = mapped_column(Text, nullable=True)
    accord5: Mapped[str | None] = mapped_column(Text, nullable=True)
    usd_per_100ml: Mapped[float | None] = mapped_column(Float, nullable=True)  # house-level estimate
    price_tier: Mapped[str | None] = mapped_column(String(16), nullable=True)

    __table_args__ = (
        Index("ix_perfumes_gender", "gender"),
        Index("ix_perfumes_rating_value", "rating_value"),
        Index("ix_perfumes_rating_count", "rating_count"),
        Index("ix_perfumes_year", "year"),
        Index("ix_perfumes_usd_per_100ml", "usd_per_100ml"),
    )


# Trigram indexes make the substring filters (note ILIKE '%oud%', house ILIKE '%ford%') index-backed.
POSTGRES_INDEXES = [
    "CREATE EXTENSION IF NOT EXISTS pg_trgm",
    "CREATE INDEX IF NOT EXISTS ix_perfumes_notes_trgm ON perfumes USING gin (notes_all gin_trgm_ops)",
    "CREATE INDEX IF NOT EXISTS ix_perfumes_brand_trgm ON perfumes USING gin (brand_search gin_trgm_ops)",
]


def make_engine(url: str, pool_size: int = 10) -> Engine:
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url, pool_size=pool_size, max_overflow=pool_size, pool_pre_ping=True)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    with factory() as session:
        yield session


def catalogue_frame(session: Session) -> pd.DataFrame:
    """Every perfume, ordered by id, with the column names src/ expects from the CSV."""
    rows = session.execute(select(Perfume).order_by(Perfume.id)).scalars().all()
    return pd.DataFrame(
        {
            "id": [r.id for r in rows],
            "url": [r.url for r in rows],
            "Perfume": [r.slug for r in rows],
            "Brand": [r.brand for r in rows],
            "Gender": [r.gender for r in rows],
            "Rating Value": [r.rating_value for r in rows],
            "Rating Count": [r.rating_count for r in rows],
            "Year": [r.year for r in rows],
            "Top": [r.top_notes for r in rows],
            "Middle": [r.middle_notes for r in rows],
            "Base": [r.base_notes for r in rows],
            **{f"mainaccord{i}": [getattr(r, f"accord{i}") for r in rows] for i in range(1, 6)},
            "usd_per_100ml": [r.usd_per_100ml for r in rows],
            "tier": [r.price_tier for r in rows],
        }
    )
