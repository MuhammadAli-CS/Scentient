import pytest
from fastapi.testclient import TestClient

from .conftest import FIXTURE_SIZE


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["catalogue_size"] == FIXTURE_SIZE


def test_request_id_is_generated_and_echoed(client: TestClient) -> None:
    assert len(client.get("/health").headers["X-Request-ID"]) == 32
    assert client.get("/health", headers={"X-Request-ID": "abc123"}).headers["X-Request-ID"] == "abc123"


def test_openapi_lists_every_endpoint(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    for p in ["/perfumes", "/search", "/perfumes/{perfume_id}/alternatives", "/predict", "/model/metrics", "/health"]:
        assert p in paths


class TestPerfumes:
    def test_default_page_is_sorted_by_rating_count(self, client: TestClient) -> None:
        body = client.get("/perfumes", params={"page_size": 5}).json()
        counts = [p["rating_count"] for p in body["items"]]
        assert counts == sorted(counts, reverse=True)
        assert body["total"] == FIXTURE_SIZE and body["pages"] == -(-FIXTURE_SIZE // 5)

    def test_pagination_does_not_overlap(self, client: TestClient) -> None:
        a = client.get("/perfumes", params={"page": 1, "page_size": 10}).json()["items"]
        b = client.get("/perfumes", params={"page": 2, "page_size": 10}).json()["items"]
        assert not {p["id"] for p in a} & {p["id"] for p in b}

    def test_note_filter(self, client: TestClient) -> None:
        items = client.get("/perfumes", params={"note": "oud", "page_size": 100}).json()["items"]
        assert items
        for p in items:
            assert any("oud" in n.lower() for n in p["notes"]["top"] + p["notes"]["middle"] + p["notes"]["base"])

    def test_house_filter_accepts_spaces(self, client: TestClient) -> None:
        items = client.get("/perfumes", params={"house": "tom ford", "page_size": 100}).json()["items"]
        assert items and {p["brand_slug"] for p in items} == {"tom-ford"}

    def test_audience_and_rating_filters(self, client: TestClient) -> None:
        items = client.get("/perfumes", params={"audience": "men", "min_rating": 4.2, "page_size": 100}).json()["items"]
        assert items and all(p["gender"] == "men" and p["rating_value"] >= 4.2 for p in items)

    def test_newest_sort(self, client: TestClient) -> None:
        years = [p["year"] for p in client.get("/perfumes", params={"sort": "newest", "page_size": 20}).json()["items"]]
        known = [y for y in years if y is not None]
        assert known == sorted(known, reverse=True)

    @pytest.mark.parametrize("params", [{"page_size": 101}, {"page": 0}, {"min_rating": 6}, {"audience": "kids"}])
    def test_invalid_params_are_422(self, client: TestClient, params: dict[str, object]) -> None:
        assert client.get("/perfumes", params=params).status_code == 422

    def test_get_one_and_404(self, client: TestClient, ids: dict[str, int]) -> None:
        body = client.get(f"/perfumes/{ids['aventus']}").json()
        assert body["name"] == "Aventus"
        assert body["price"] == {"usd_per_100ml": 450.0, "tier": "Luxury niche"}
        assert client.get("/perfumes/999999").status_code == 404

    def test_price_filters_and_cheapest_sort(self, client: TestClient) -> None:
        items = client.get("/perfumes", params={"tier": ["Budget", "Mid-range"], "page_size": 100}).json()["items"]
        assert items and all(p["price"]["tier"] in {"Budget", "Mid-range"} for p in items)
        items = client.get("/perfumes", params={"max_price": 60, "sort": "cheapest", "page_size": 50}).json()["items"]
        prices = [p["price"]["usd_per_100ml"] for p in items]
        assert prices and max(prices) <= 60 and prices == sorted(prices)
        assert client.get("/perfumes", params={"tier": "Cheap"}).status_code == 422


class TestMatch:
    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("dior savage", "Sauvage by Dior"),  # typo
            ("br540", "Baccarat Rouge 540 by Maison Francis Kurkdjian"),  # shorthand
            ("creed aventus", "Aventus by Creed"),
        ],
    )
    def test_resolves_names(self, client: TestClient, query: str, expected: str) -> None:
        assert client.get("/perfumes/match", params={"q": query}).json()[0]["label"].startswith(expected)


class TestSearch:
    def test_results_are_ranked_and_relevant(self, client: TestClient) -> None:
        body = client.get("/search", params={"notes": "vanilla tonka", "limit": 10}).json()
        scores = [r["score"] for r in body["results"]]
        assert scores == sorted(scores, reverse=True) and 0 < scores[-1] <= scores[0] <= 1
        top = body["results"][0]["perfume"]
        assert any(
            w in " ".join(top["notes"]["top"] + top["notes"]["middle"] + top["notes"]["base"]).lower()
            for w in ("vanilla", "tonka")
        )

    def test_filters_apply(self, client: TestClient) -> None:
        results = client.get("/search", params={"notes": "rose", "audience": "women", "min_ratings": 5000}).json()[
            "results"
        ]
        assert results and all(
            r["perfume"]["gender"] == "women" and r["perfume"]["rating_count"] >= 5000 for r in results
        )

    def test_unknown_words_return_empty(self, client: TestClient) -> None:
        assert client.get("/search", params={"notes": "zzzqqq"}).json()["results"] == []

    def test_requires_notes(self, client: TestClient) -> None:
        assert client.get("/search").status_code == 422

    def test_repeat_query_hits_cache(self, client: TestClient) -> None:
        before = client.get("/metrics").json()["caches"]["search"]["hits"]
        client.get("/search", params={"notes": "Iris  Orris"})
        client.get("/search", params={"notes": "iris orris"})  # same after normalization
        assert client.get("/metrics").json()["caches"]["search"]["hits"] == before + 1


class TestAlternatives:
    def test_aventus_clones_rank_high(self, client: TestClient, ids: dict[str, int]) -> None:
        body = client.get(f"/perfumes/{ids['aventus']}/alternatives", params={"limit": 10, "min_ratings": 0}).json()
        names = [r["perfume"]["name"] for r in body["results"]]
        assert body["base"]["name"] == "Aventus"
        assert "Club De Nuit Intense Man" in names
        sims = [r["similarity"] for r in body["results"]]
        assert sims == sorted(sims, reverse=True)
        assert all(r["perfume"]["brand_slug"] != "creed" for r in body["results"])  # same house hidden by default

    def test_shared_notes_are_really_shared(self, client: TestClient, ids: dict[str, int]) -> None:
        body = client.get(f"/perfumes/{ids['br540']}/alternatives").json()
        base = {n.lower() for k in ("top", "middle", "base") for n in body["base"]["notes"][k]}
        for r in body["results"]:
            assert set(r["shared_notes"]) <= base

    def test_excludes_its_own_hair_mist(self, client: TestClient, ids: dict[str, int]) -> None:
        body = client.get(
            f"/perfumes/{ids['br540']}/alternatives", params={"hide_same_house": False, "min_ratings": 0, "limit": 50}
        ).json()
        assert "baccarat-rouge-540-scented-hair-mist" not in {r["perfume"]["slug"] for r in body["results"]}

    def test_clones_only(self, client: TestClient, ids: dict[str, int]) -> None:
        body = client.get(
            f"/perfumes/{ids['aventus']}/alternatives", params={"clones_only": True, "min_ratings": 0}
        ).json()
        assert body["results"] and all(
            r["perfume"]["brand_slug"] in {"armaf", "lattafa-perfumes", "afnan", "la-rive", "maison-alhambra", "zara"}
            for r in body["results"]
        )

    def test_cheaper_only_reports_savings(self, client: TestClient, ids: dict[str, int]) -> None:
        body = client.get(
            f"/perfumes/{ids['aventus']}/alternatives", params={"cheaper_only": True, "min_ratings": 0, "limit": 20}
        ).json()
        base_usd = body["base"]["price"]["usd_per_100ml"]
        assert body["results"]
        for r in body["results"]:
            usd = r["perfume"]["price"]["usd_per_100ml"]
            assert usd < base_usd and r["saving_usd"] == pytest.approx(base_usd - usd)

    def test_max_price(self, client: TestClient, ids: dict[str, int]) -> None:
        body = client.get(f"/perfumes/{ids['br540']}/alternatives", params={"max_price": 50, "min_ratings": 0}).json()
        assert body["results"] and all(r["perfume"]["price"]["usd_per_100ml"] <= 50 for r in body["results"])

    def test_unknown_perfume_is_404(self, client: TestClient) -> None:
        assert client.get("/perfumes/999999/alternatives").status_code == 404


class TestPredict:
    def test_vanillin_smells_of_vanilla(self, client: TestClient) -> None:
        r = client.post("/predict", json={"smiles": "COc1cc(C=O)ccc1O"})
        assert r.status_code == 200
        body = r.json()
        assert "vanilla" in body["top_descriptors"] and len(body["top_descriptors"]) == 3
        probs = [d["probability"] for d in body["descriptors"]]
        assert len(probs) == 15 and probs == sorted(probs, reverse=True) and all(0 <= p <= 1 for p in probs)
        assert all(0 < d["typical"] < 1 for d in body["descriptors"])
        assert "vanilla" in body["known_descriptors"]  # vanillin is in the training data

    def test_equivalent_smiles_share_a_cache_entry(self, client: TestClient) -> None:
        before = client.get("/metrics").json()["caches"]["predict"]
        a = client.post("/predict", json={"smiles": "OCCc1ccccc1"}).json()
        b = client.post("/predict", json={"smiles": "c1ccc(CCO)cc1"}).json()  # same molecule, different SMILES
        after = client.get("/metrics").json()["caches"]["predict"]
        assert a["descriptors"] == b["descriptors"]
        assert after["hits"] == before["hits"] + 1

    def test_unseen_molecule(self, client: TestClient) -> None:
        body = client.post("/predict", json={"smiles": "CCOC(=O)/C=C/c1ccccc1"}).json()  # ethyl cinnamate
        assert body["known_descriptors"] is None
        assert {"balsamic", "sweet", "fruity"} & set(body["top_descriptors"])

    @pytest.mark.parametrize(
        "payload",
        [
            {"smiles": "not-a-molecule(("},
            {"smiles": "C1CC"},  # unclosed ring
            {"smiles": ""},
            {"smiles": "   "},
            {"smiles": "C" * 501},  # too long
            {},
            {"smiles": 42},
        ],
    )
    def test_bad_smiles_is_422(self, client: TestClient, payload: dict[str, object]) -> None:
        r = client.post("/predict", json=payload)
        assert r.status_code == 422
        assert "detail" in r.json()


def test_model_metrics_include_artifact_hash(client: TestClient) -> None:
    body = client.get("/model/metrics").json()
    assert body["macro_auc"] == pytest.approx(0.8658) and body["top3_hit_rate"] == pytest.approx(0.8832)
    assert body["n_labels"] == 138 and len(body["per_label"]) == 138 and body["n_molecules"] == 4983
    assert len(body["artifact"]["sha256"]) == 16 and "odor_model.pkl" in body["artifact"]["files"]


def test_metrics_count_requests(client: TestClient) -> None:
    body = client.get("/metrics").json()
    assert body["requests_total"] > 0 and body["error_rate_5xx"] == 0.0
    assert body["responses_by_class"]["2xx"] > 0
