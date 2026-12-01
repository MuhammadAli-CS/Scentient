"""Median Postgres execution time of the /perfumes filters with and without index scans.

    SCENTIENT_DATABASE_URL=postgresql+psycopg://... python scripts/bench_indexes.py [runs]

Uses EXPLAIN ANALYZE's "Execution Time". "Without" disables index and bitmap scans for the
session, which forces the sequential scan the table would need if the indexes didn't exist.
"""

import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import text  # noqa: E402

from scentient_api.config import Settings  # noqa: E402
from scentient_api.db import make_engine  # noqa: E402

QUERIES = {
    "note contains 'oud'": "SELECT count(*) FROM perfumes WHERE notes_all ILIKE '%oud%'",
    "house contains 'tom ford'": "SELECT count(*) FROM perfumes WHERE brand_search ILIKE '%tom ford%'",
    "note 'vanilla', women, rating >= 4": (
        "SELECT id FROM perfumes WHERE notes_all ILIKE '%vanilla%' AND gender = 'women' AND rating_value >= 4 "
        "ORDER BY rating_count DESC LIMIT 20"
    ),
}


def median_ms(conn, sql: str, runs: int) -> tuple[float, str]:
    times, plan = [], ""
    for _ in range(runs):
        rows = [r[0] for r in conn.execute(text(f"EXPLAIN ANALYZE {sql}"))]
        times.append(float(re.search(r"Execution Time: ([\d.]+)", rows[-1]).group(1)))
        plan = "index" if any("Index" in r for r in rows) else "seq scan"
    return statistics.median(times), plan


def main() -> None:
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    engine = make_engine(Settings().database_url)
    with engine.connect() as conn:
        n = conn.execute(text("SELECT count(*) FROM perfumes")).scalar()
        print(f"{n:,} perfumes, median of {runs} runs")
        for label, sql in QUERIES.items():
            with_idx, plan_a = median_ms(conn, sql, runs)
            conn.execute(text("SET enable_indexscan = off; SET enable_bitmapscan = off"))
            without, plan_b = median_ms(conn, sql, runs)
            conn.execute(text("RESET enable_indexscan; RESET enable_bitmapscan"))
            print(f"{label:38s} {plan_a}: {with_idx:6.2f} ms   {plan_b}: {without:6.2f} ms")


if __name__ == "__main__":
    main()
