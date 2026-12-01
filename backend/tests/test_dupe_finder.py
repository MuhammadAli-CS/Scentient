"""Unit tests for the dupe-finder ranking rules, on small synthetic catalogues."""

import pandas as pd
import pytest

from scentient_api.config import Settings
from scentient_api.ml import import_src

import_src(Settings().src_dir)
from dupe_finder import DupeFinder, is_clone_house  # noqa: E402


def catalogue(rows: list[dict[str, str]]) -> pd.DataFrame:
    base = {
        "url": "",
        "Year": 2020,
        "Rating Value": 4.0,
        "Rating Count": 100,
        "Gender": "unisex",
        **{f"mainaccord{i}": None for i in range(1, 6)},
    }
    out = []
    for i, r in enumerate(rows):
        row = {**base, "url": f"u{i}", **r}
        out.append(row)
    return pd.DataFrame(out)


# "musk" is everywhere, so it is a common (low-weight) note; "saffron" and "oud" are rare.
FILLER = [
    {"Perfume": f"filler-{i}", "Brand": f"house{i}", "Top": "lemon", "Middle": "rose", "Base": "musk"}
    for i in range(30)
]


def rank(rows: list[dict[str, str]], base: int = 0) -> list[str]:
    finder = DupeFinder(df=catalogue(rows + FILLER))
    res = finder.find_dupes(base_idx=base, top_n=len(rows) + len(FILLER))
    return res["Perfume"].tolist()


def test_identical_notes_rank_first() -> None:
    rows = [
        {"Perfume": "target", "Brand": "a", "Top": "saffron", "Middle": "jasmine", "Base": "oud"},
        {"Perfume": "partial", "Brand": "b", "Top": "saffron", "Middle": "violet", "Base": "cedar"},
        {"Perfume": "twin", "Brand": "c", "Top": "saffron", "Middle": "jasmine", "Base": "oud"},
    ]
    assert rank(rows)[:2] == ["twin", "partial"]


def test_same_layer_beats_cross_layer() -> None:
    rows = [
        {"Perfume": "target", "Brand": "a", "Top": "saffron", "Middle": "jasmine", "Base": "oud"},
        {"Perfume": "swapped", "Brand": "b", "Top": "oud", "Middle": "jasmine", "Base": "saffron"},
        {"Perfume": "aligned", "Brand": "c", "Top": "saffron", "Middle": "jasmine", "Base": "oud"},
    ]
    order = rank(rows)
    assert order.index("aligned") < order.index("swapped")


def test_rare_note_outweighs_common_note() -> None:
    rows = [
        {"Perfume": "target", "Brand": "a", "Top": "saffron", "Middle": "rose", "Base": "musk"},
        {"Perfume": "shares-rare", "Brand": "b", "Top": "saffron", "Middle": "iris", "Base": "amber"},
        {"Perfume": "shares-common", "Brand": "c", "Top": "pepper", "Middle": "iris", "Base": "musk"},
    ]
    order = rank(rows)
    assert order.index("shares-rare") < order.index("shares-common")


def test_same_house_flanker_is_penalized() -> None:
    rows = [
        {"Perfume": "target", "Brand": "house-x", "Top": "saffron", "Middle": "jasmine", "Base": "oud"},
        {"Perfume": "flanker", "Brand": "house-x", "Top": "saffron", "Middle": "jasmine", "Base": "oud"},
        {"Perfume": "other", "Brand": "house-y", "Top": "saffron", "Middle": "jasmine", "Base": "oud"},
    ]
    assert rank(rows)[:2] == ["other", "flanker"]


def test_excludes_the_perfume_itself_and_its_hair_mist() -> None:
    rows = [
        {"Perfume": "target", "Brand": "a", "Top": "saffron", "Middle": "jasmine", "Base": "oud"},
        {"Perfume": "target-hair-mist", "Brand": "a", "Top": "saffron", "Middle": "jasmine", "Base": "oud"},
        {"Perfume": "twin", "Brand": "c", "Top": "saffron", "Middle": "jasmine", "Base": "oud"},
    ]
    order = rank(rows)
    assert "target" not in order and "target-hair-mist" not in order and order[0] == "twin"


def test_similarity_is_a_percentage() -> None:
    rows = [
        {"Perfume": "target", "Brand": "a", "Top": "saffron", "Middle": "jasmine", "Base": "oud"},
        {"Perfume": "twin", "Brand": "c", "Top": "saffron", "Middle": "jasmine", "Base": "oud"},
    ]
    res = DupeFinder(df=catalogue(rows + FILLER)).find_dupes(base_idx=0, top_n=5)
    assert ((res["Similarity (%)"] >= 0) & (res["Similarity (%)"] <= 100)).all()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("dior savage", "sauvage"),
        ("sauvage", "sauvage"),
        ("dior sauvage", "sauvage"),
    ],
)
def test_name_search_tolerates_typos(query: str, expected: str) -> None:
    rows = [
        {"Perfume": "dior", "Brand": "dior", "Top": "a", "Middle": "b", "Base": "c"},
        {"Perfume": "sauvage", "Brand": "dior", "Top": "a", "Middle": "b", "Base": "c", "Rating Count": 20000},
        {"Perfume": "eau-sauvage", "Brand": "dior", "Top": "a", "Middle": "b", "Base": "c"},
    ]
    finder = DupeFinder(df=catalogue(rows))
    pos, _ = finder.search(query, limit=1)[0]
    assert finder.df.iloc[pos]["Perfume"] == expected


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


def test_vectorized_matches_reference_loop() -> None:
    from pathlib import Path

    csv = Path(__file__).parent / "fixtures" / "perfumes_sample.csv"
    finder = DupeFinder(data_path=str(csv))
    for idx in range(0, len(finder.df), 7):  # 45 different base perfumes
        fast = finder.find_dupes(base_idx=idx, top_n=40)
        ref = reference_find_dupes(finder, idx, 40)
        assert fast["Similarity (%)"].tolist() == pytest.approx(ref["Similarity (%)"].tolist(), abs=0.011)
        # Same perfumes in the same order, except where floating-point noise reorders an exact tie.
        same = fast["index"].to_numpy() == ref["index"].to_numpy()
        tied = fast["Similarity (%)"].to_numpy() == ref["Similarity (%)"].to_numpy()
        assert (same | tied).all()
