"""Load data/perfumes.csv (with data/brand_prices.csv) into the database named by SCENTIENT_DATABASE_URL.

python scripts/load_catalogue.py [--csv PATH] [--if-empty]
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import inspect, text  # noqa: E402

from scentient_api.config import REPO_ROOT, Settings  # noqa: E402
from scentient_api.db import make_engine  # noqa: E402
from scentient_api.loader import load_catalogue  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=REPO_ROOT / "data" / "perfumes.csv")
    parser.add_argument("--prices", type=Path, default=REPO_ROOT / "data" / "brand_prices.csv")
    parser.add_argument("--if-empty", action="store_true", help="Skip if the perfumes table already has rows")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    engine = make_engine(Settings().database_url)
    for _attempt in range(30):  # the database container may still be starting
        try:
            with engine.connect():
                break
        except Exception as e:  # noqa: BLE001
            logging.info("waiting for database (%s)", type(e).__name__)
            time.sleep(1)
    if args.if_empty and inspect(engine).has_table("perfumes"):
        with engine.connect() as conn:
            if conn.execute(text("SELECT count(*) FROM perfumes")).scalar():
                logging.info("perfumes table already loaded; nothing to do")
                return
    t = time.perf_counter()
    n = load_catalogue(engine, args.csv, args.prices)
    logging.info("loaded %d perfumes in %.1fs", n, time.perf_counter() - t)


if __name__ == "__main__":
    main()
