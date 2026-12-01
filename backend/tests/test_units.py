from pathlib import Path

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from scentient_api.cache import LRUCache
from scentient_api.main import is_clone_house
from scentient_api.ml import model_card, to_list

from .conftest import FIXTURE_SIZE


def test_lru_cache_hits_and_evicts() -> None:
    calls: list[int] = []
    cache = LRUCache(maxsize=2)

    def compute(k: int) -> int:
        calls.append(k)
        return k * 10

    assert cache.get_or_compute(1, lambda: compute(1)) == 10
    assert cache.get_or_compute(1, lambda: compute(1)) == 10
    cache.get_or_compute(2, lambda: compute(2))
    cache.get_or_compute(3, lambda: compute(3))  # evicts 1, the least recently used
    cache.get_or_compute(1, lambda: compute(1))
    assert calls == [1, 2, 3, 1]
    assert cache.stats() == {"enabled": True, "size": 2, "hits": 1, "misses": 4}


def test_disabled_cache_always_computes() -> None:
    cache = LRUCache(enabled=False)
    calls = []
    for _ in range(3):
        cache.get_or_compute("k", lambda: calls.append(1))
    assert len(calls) == 3


@pytest.mark.parametrize(
    ("slug", "expected"),
    [
        ("lattafa-perfumes", True),
        ("armaf", True),
        ("zara", True),
        ("zara-home", True),
        ("creed", False),
        ("lattafa", True),
        ("armani", False),
        ("giorgio-armani", False),
    ],
)
def test_is_clone_house(slug: str, expected: bool) -> None:
    assert is_clone_house(slug) is expected


def test_to_list() -> None:
    assert to_list("rose, oud ,") == ["rose", "oud"]
    assert to_list(None) == [] and to_list(float("nan")) == []


def test_model_card_hash_is_stable() -> None:
    models = Path(__file__).resolve().parents[2] / "models"
    assert model_card(models)["artifact"] == model_card(models)["artifact"]


def test_loader_built_schema(engine: Engine) -> None:
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM perfumes")).scalar() == FIXTURE_SIZE
        row = conn.execute(
            text(
                "SELECT gender, notes_all, brand_search, usd_per_100ml, price_tier FROM perfumes WHERE slug = 'aventus'"
            )
        ).one()
    assert row.gender == "men" and "pineapple" in row.notes_all and row.brand_search == "creed"
    assert row.usd_per_100ml == 450 and row.price_tier == "Luxury niche"
    names = {ix["name"] for ix in inspect(engine).get_indexes("perfumes")}
    assert {"ix_perfumes_gender", "ix_perfumes_rating_value", "ix_perfumes_rating_count"} <= names
    if engine.dialect.name == "postgresql":
        assert {"ix_perfumes_notes_trgm", "ix_perfumes_brand_trgm"} <= names
