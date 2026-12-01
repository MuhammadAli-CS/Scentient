"""Compare the vectorized dupe finder with the original row-by-row loop on the full catalogue.

    python scripts/bench_dupe_finder.py

Prints how many base perfumes give identical top-50 results, and the mean time per call.
"""

import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "backend")]
logging.disable(logging.INFO)

from dupe_finder import DupeFinder  # noqa: E402

from tests.test_dupe_finder import reference_find_dupes  # noqa: E402

NAMES = [
    "aventus",
    "baccarat-rouge-540",
    "sauvage",
    "lost-cherry",
    "black-opium",
    "althair",
    "light-blue",
    "la-vie-est-belle",
]


def main() -> None:
    f = DupeFinder(data_path=str(ROOT / "data" / "fragrantica_cleaned.csv"))
    bases = [int(np.flatnonzero(f.df.Perfume == n)[0]) for n in NAMES] + list(range(0, len(f.df), 4000))
    t_fast = t_ref = 0.0
    identical = 0
    for b in bases:
        t = time.perf_counter()
        fast = f.find_dupes(base_idx=b, top_n=50)
        t_fast += time.perf_counter() - t
        t = time.perf_counter()
        ref = reference_find_dupes(f, b, 50)
        t_ref += time.perf_counter() - t
        same = (fast["index"].to_numpy() == ref["index"].to_numpy()).all()
        identical += bool(same and np.allclose(fast["Similarity (%)"], ref["Similarity (%)"], atol=0.011))
    n = len(bases)
    print(f"{identical}/{n} base perfumes: identical top-50 lists and similarities")
    print(
        f"mean per call over {len(f.df):,} perfumes: "
        f"loop {t_ref / n * 1000:.0f} ms, vectorized {t_fast / n * 1000:.0f} ms"
    )


if __name__ == "__main__":
    main()
