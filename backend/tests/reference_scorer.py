"""The original row-by-row dupe scorer, kept as the reference the vectorized one must match.

Used by tests/test_dupe_finder.py, scripts/bench_dupe_finder.py and loadtest/reference_app.py.
No pytest import, so it can run inside the API image.
"""

import pandas as pd
from dupe_finder import DupeFinder, is_clone_house


def reference_find_dupes(finder: DupeFinder, idx: int, top_n: int) -> pd.DataFrame:
    """The original row-by-row implementation, kept here to prove the vectorized one matches it."""
    base = finder.df.iloc[idx]
    notes_a = {"top": base["Top"], "mid": base["Middle"], "base": base["Base"]}
    results = []
    for i, row in finder.df.iterrows():
        if i == idx or (finder._is_variant.iat[i] and base["SearchKey"] in row["SearchKey"]):
            continue
        notes_b = {"top": row["Top"], "mid": row["Middle"], "base": row["Base"]}
        sim = (
            finder._calculate_cross_layer_sim(notes_a, notes_b) * 0.75
            + finder._calculate_accord_sim(base["Accords"], row["Accords"]) * 0.25
        )
        brand_a, brand_b = str(base["Brand"]).strip().lower(), str(row["Brand"]).strip().lower()
        if brand_b == brand_a:
            sim *= 0.9
        elif is_clone_house(brand_b):
            sim *= 1.08
        if row["Gender"] == base["Gender"]:
            sim *= 1.05
        results.append({"index": i, "Similarity (%)": round(min(sim * 100, 100), 2)})
    results.sort(key=lambda x: x["Similarity (%)"], reverse=True)
    return pd.DataFrame(results[:top_n])
