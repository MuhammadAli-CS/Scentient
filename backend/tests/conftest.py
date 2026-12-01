"""Fixtures: a test database loaded from a 310-perfume slice of the real catalogue, and an API client.

Set SCENTIENT_TEST_DATABASE_URL to run against Postgres (CI does). Otherwise a
throwaway SQLite file is used, so the suite also runs without a database server.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine

from scentient_api.config import REPO_ROOT, Settings
from scentient_api.db import make_engine
from scentient_api.loader import load_catalogue
from scentient_api.main import create_app
from scentient_api.ml import import_src

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "perfumes_sample.csv"
PRICES_CSV = REPO_ROOT / "data" / "brand_prices.csv"
FIXTURE_SIZE = sum(1 for _ in FIXTURE_CSV.open()) - 1

import_src(Settings().src_dir)


@pytest.fixture(scope="session")
def database_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    return os.environ.get("SCENTIENT_TEST_DATABASE_URL") or f"sqlite:///{tmp_path_factory.mktemp('db') / 'test.db'}"


@pytest.fixture(scope="session")
def engine(database_url: str) -> Iterator[Engine]:
    eng = make_engine(database_url)
    load_catalogue(eng, FIXTURE_CSV, PRICES_CSV)
    yield eng
    eng.dispose()


@pytest.fixture(scope="session")
def settings(database_url: str, engine: Engine) -> Settings:
    return Settings(database_url=database_url, log_level="WARNING")


@pytest.fixture(scope="session")
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture(scope="session")
def ids(client: TestClient) -> dict[str, int]:
    """Catalogue ids for perfumes the tests refer to by name."""

    def first(q: str) -> int:
        r = client.get("/perfumes/match", params={"q": q, "limit": 1})
        assert r.status_code == 200
        return int(r.json()[0]["id"])

    return {"aventus": first("creed aventus"), "br540": first("baccarat rouge 540"), "sauvage": first("dior sauvage")}
