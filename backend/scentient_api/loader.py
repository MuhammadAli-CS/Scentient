"""One-off load of the Fragrantica CSV into Postgres (or SQLite for tests)."""

import logging
import math
from pathlib import Path

import pandas as pd
from sqlalchemy import insert, text
from sqlalchemy.engine import Engine

from .db import POSTGRES_INDEXES, Base, Perfume

log = logging.getLogger("scentient.loader")


def _clean(v: object) -> str | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = str(v).strip()
    return s or None


def _price(v: object) -> float | None:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)  # type: ignore[arg-type]


def read_catalogue_csv(path: Path, prices_csv: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", low_memory=False)
    if prices_csv is not None and prices_csv.exists():
        df = df.merge(pd.read_csv(prices_csv), on="Brand", how="left")
    df["Rating Value"] = pd.to_numeric(df["Rating Value"].astype(str).str.replace(",", "."), errors="coerce").fillna(
        0.0
    )
    df["Rating Count"] = pd.to_numeric(df["Rating Count"].astype(str).str.replace(",", ""), errors="coerce").fillna(0)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    return df.drop_duplicates("url").reset_index(drop=True)


def load_catalogue(engine: Engine, csv_path: Path, prices_csv: Path | None = None, replace: bool = True) -> int:
    """Create the schema, load every row (with house price estimates), and add indexes. Returns the row count."""
    df = read_catalogue_csv(csv_path, prices_csv)
    if replace:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    records = []
    for row in df.to_dict("records"):
        get = row.get
        top, mid, base = _clean(get("Top")), _clean(get("Middle")), _clean(get("Base"))
        year = get("Year")
        records.append(
            {
                "url": get("url"),
                "slug": str(get("Perfume")),
                "brand": str(get("Brand")),
                "brand_search": str(get("Brand")).lower().replace("-", " "),
                "country": _clean(get("Country")),
                "gender": str(get("Gender")).lower(),
                "rating_value": float(get("Rating Value") or 0.0),
                "rating_count": int(get("Rating Count") or 0),
                "year": None if year is None or pd.isna(year) else int(year),
                "top_notes": top,
                "middle_notes": mid,
                "base_notes": base,
                "notes_all": " | ".join(x for x in (top, mid, base) if x).lower(),
                "perfumer1": _clean(get("Perfumer1")),
                "perfumer2": _clean(get("Perfumer2")),
                **{f"accord{i}": _clean(get(f"mainaccord{i}")) for i in range(1, 6)},
                "usd_per_100ml": _price(get("usd_per_100ml")),
                "price_tier": _clean(get("tier")),
            }
        )

    with engine.begin() as conn:
        for start in range(0, len(records), 2000):
            conn.execute(insert(Perfume), records[start : start + 2000])
        if engine.dialect.name == "postgresql":
            for stmt in POSTGRES_INDEXES:
                conn.execute(text(stmt))
            conn.execute(text("ANALYZE perfumes"))
    log.info("loaded %d perfumes from %s", len(records), csv_path)
    return len(records)
