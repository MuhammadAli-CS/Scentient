[![License: BUSL-1.1](https://img.shields.io/badge/license-BUSL--1.1-blue.svg)](./LICENSE)
[![CI](https://github.com/MuhammadAli-CS/Scentient/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhammadAli-CS/Scentient/actions/workflows/ci.yml)

# Scentient

Explore 46,888 Fragrantica perfumes, find cheaper alternatives by note structure, and predict how a molecule smells from its structure.

The repository holds two versions:

- **v2, a web service.** It has a FastAPI backend, Postgres, and a React + TypeScript frontend, packaged with Docker. Tests and CI run on every pull request, and the AWS deployment is defined as code.
- **v1, a Streamlit app.** It is [`app.py`](app.py), still running on Streamlit Community Cloud until v2 is live.

Both share the ML code in [`src/`](src/). v2 wraps it and doesn't retrain anything. Its only changes to `src/` make inference faster, and tests show the outputs are identical.

## Run it

```sh
docker compose up --build        # web app: http://localhost:8080   API docs: http://localhost:8000/docs
```

This starts Postgres, loads the catalogue into it once, and starts the API and the web app. To build behind an HTTPS proxy with its own CA, use [`scripts/docker-build-local.sh`](scripts/docker-build-local.sh) before `docker compose up`.

To develop without Docker, run three things in three terminals:

```sh
# 1. Postgres
docker run -d -p 5432:5432 -e POSTGRES_USER=scentient -e POSTGRES_PASSWORD=scentient -e POSTGRES_DB=scentient postgres:16-alpine

# 2. API (Python 3.12)
cd backend && pip install -r requirements.txt -r requirements-dev.txt
python scripts/load_catalogue.py
uvicorn scentient_api.main:create_app --factory --reload

# 3. Web
cd web && npm ci && npm run dev    # http://localhost:5173
```

The old Streamlit app still runs with `pip install -r requirements.txt && streamlit run app.py`.

## Architecture

```
React + TS (Vite) ──/api──► FastAPI (uvicorn workers) ──► Postgres 16
  typed client generated     loads once at startup:       catalogue table, btree + pg_trgm indexes
  from the OpenAPI spec      catalogue, TF-IDF index,
                             dupe finder, odor model (src/)
```

| Endpoint | What it does |
| --- | --- |
| `GET /perfumes` | Filters the catalogue in SQL by note, house, rating, audience, price tier and maximum price, with pagination and sorting. |
| `GET /search?notes=` | Ranks perfumes by TF-IDF similarity to a list of notes and accords. |
| `GET /perfumes/{id}/alternatives` | Runs the dupe finder: rarity-weighted, aware of note layers, with flankers penalized. It can keep only cheaper houses or set a maximum price, and reports the estimated saving. |
| `GET /perfumes/match?q=` | Resolves a typed name, tolerating typos and shorthand ("dior savage", "br540"). |
| `POST /predict` | Scores 138 odor descriptors for a SMILES string and returns the top 15, each with its base rate. Training molecules also come back with their true labels. An unparseable SMILES returns 422. |
| `GET /model/metrics` | Returns the model's cross-validation metrics and a content hash of its artifacts. |
| `GET /health` | Health check. |
| `GET /metrics` | Request counts, 5xx error rate and cache hit counts, for the worker process that answers. |

Every request is logged as one JSON line with an `X-Request-ID`, which the frontend shows on errors. Search, alternatives and predict results are held in an in-memory LRU cache. Set `SCENTIENT_CACHE_ENABLED=false` to turn it off.

## Measured results

Every number below comes from a run of the command next to it. The raw outputs are in [`loadtest/results/`](loadtest/results/).

**Setup for the local measurements:**
- **Stack:** `docker compose` on one machine with 4 vCPU (Intel Xeon, 2.1 GHz) and 15 GB RAM.
- **API:** 2 uvicorn workers.
- **Load generator:** k6 2.4.0, closed loop with no think time, a 15 s warm-up, then 60 s measured per endpoint. k6 ran on the same machine, so it competed with the API for CPU.

**These are not AWS numbers.** See [AWS](#aws).

### Latency under load

Run with `loadtest/run.sh LABEL ENDPOINT VUS 60s`.

| Endpoint | Configuration | Concurrent users | p50 | p95 | p99 | Requests/s | Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `GET /search` | no cache | 20 | 63.8 ms | 114.2 ms | 135.5 ms | 346 | 0% |
| `GET /search` | no cache | 50 | 141.4 ms | 215.8 ms | 261.8 ms | 339 | 0% |
| `GET /search` | cache, hot queries | 20 | 17.2 ms | 25.2 ms | 30.7 ms | 1,102 | 0% |
| `GET /perfumes/{id}/alternatives` | original row-loop scorer, no cache | 20 | 22,434 ms | 54,421 ms | 56,727 ms | 0.4 | 0% |
| `GET /perfumes/{id}/alternatives` | vectorized scorer, no cache | 20 | 281.9 ms | 425.3 ms | 496.4 ms | 69 | 0% |
| `GET /perfumes/{id}/alternatives` | vectorized, cache, hot queries | 20 | 20.4 ms | 29.1 ms | 34.8 ms | 934 | 0% |
| `POST /predict` | no cache | 20 | 1,935 ms | 3,784 ms | 3,894 ms | 7.8 | 0% |
| `POST /predict` | cache, hot queries | 20 | 24.5 ms | 38.4 ms | 45.9 ms | 767 | 0% |

Each user picks an input at random for every request, from a fixed set for each endpoint:
- **Search:** 40 note queries.
- **Alternatives:** the 200 most-rated perfumes.
- **Predict:** 20 molecules.

"Hot queries" means the cache was warm. Every input repeats, so after the warm-up almost every request is a hit; for search, 40,619 hits against 45 misses on the worker that answered `/metrics`. The no-cache rows show the cost of a query nobody has made before.

Notes on the rows:
- **Original row-loop scorer:** this row ran the same image, database and worker count, with the original scorer swapped back in by [`loadtest/reference_app.py`](loadtest/reference_app.py). It completed only 34 requests in 60 s. Both versions return identical alternatives.
- **Predict without the cache:** about 200 ms of CPU per molecule, almost all of it computing Mordred descriptors, so 2 workers saturate at about 8 requests/s.

### Faster dupe finder and model inference

Neither change touches a model or a ranking. Both are checked against the original code.

| | Before | After | Same output? |
| --- | ---: | ---: | --- |
| Dupe finder, one call over 46,888 perfumes | 2,834 ms (Python row loop) | 18 ms (sparse matrices) | Identical top-50 lists for 20 of 20 base perfumes |
| Odor model inference, one molecule | 253 ms (pandas preprocessing) | 8.3 ms (NumPy) | Outputs within 3e-15, identical rankings for 500 molecules |

Reproduce the dupe finder row with `python backend/scripts/bench_dupe_finder.py`. Tests keep both equivalences enforced:
- **Dupe finder:** [`backend/tests/test_dupe_finder.py`](backend/tests/test_dupe_finder.py) compares the new scorer against the original row loop, which is kept in [`backend/tests/reference_scorer.py`](backend/tests/reference_scorer.py).
- **Model inference:** [`backend/tests/test_model_inference.py`](backend/tests/test_model_inference.py) compares the new path against the original pandas and sklearn code.

### Postgres indexes

Medians of 20 `EXPLAIN ANALYZE` runs over 46,888 rows, with index scans allowed and then disabled. Run with `python backend/scripts/bench_indexes.py`.

| Filter | Index used | Sequential scan |
| --- | ---: | ---: |
| Note contains "oud" (trigram GIN index) | 6.00 ms | 53.19 ms |
| House contains "tom ford" (trigram GIN index) | 0.23 ms | 22.08 ms |
| Note "vanilla", women, rating ≥ 4, top 20 by rating count | 0.42 ms | 51.56 ms |

### Cold start

Five restarts of the API container, timed until `/health` answers. Run with `scripts/measure_cold_start.sh 5`.

| | Median |
| --- | ---: |
| Container start to healthy | 17.62 s |
| App startup inside that | 13.16 s |

App startup means reading the catalogue from Postgres, building the TF-IDF index and dupe finder, loading the model, and warming up the descriptor calculator. With 2 workers the API container uses about 1.2 GB.

### Tests and coverage

| Suite | Tests | Line coverage | Command |
| --- | ---: | ---: | --- |
| Backend (pytest, on Postgres in CI) | 66 | 96% | `cd backend && pytest` |
| Frontend (Vitest) | 24 | 94.3% | `cd web && npm run coverage` |

[CI](.github/workflows/ci.yml) runs on every pull request:
- ruff and mypy on the backend;
- eslint and tsc on the frontend;
- a check that the OpenAPI document and the generated TypeScript types are current;
- both test suites;
- both Docker image builds;
- a `docker compose up` smoke test through nginx.

### AWS

The deployment is defined in [`infra/aws/`](infra/aws/README.md):
- **API:** ECS Fargate behind an ALB.
- **Frontend:** a private S3 bucket behind CloudFront, with `/api` served from the same domain.
- **Database:** Postgres on RDS or Neon, with its URL in Secrets Manager.
- **Deploys:** [GitHub Actions](.github/workflows/deploy.yml) through OIDC, so no AWS keys are stored.

**Not yet deployed:** there is no public URL and there are no AWS latency numbers yet. After the one-time setup in [`infra/aws/README.md`](infra/aws/README.md), run the deploy workflow with the load-test option ticked. It runs the same k6 script against the public URL, and its output is what belongs here.

## Odor model

- **Training data:** 4,983 odorants, each tagged with any of 138 odor descriptors. They are the curated GoodScents and Leffingwell data released with the Principal Odor Map paper (Lee et al., *Science* 2023) through [OpenPOM](https://github.com/ARY2260/openpom).
- **Features:** RDKit parses the SMILES and Mordred computes descriptors, of which 1,409 informative ones are kept.
- **Model:** one-vs-rest logistic regression and two small neural networks, averaged. A random forest scored about the same but was about 1 GB.
- **Accuracy (5-fold cross-validation):**
  - **Top-3 hit rate:** 88%, meaning at least one of the top three predicted descriptors is a true one. Always guessing the three most common descriptors gets 63%.
  - **Average ROC AUC:** 0.87 across all 138 descriptors.

Details are in [`models/metrics.json`](models/metrics.json), and `/model/metrics` serves them with an artifact hash.

```sh
python src/main.py --train                        # cross-validate and refit (a few minutes; descriptors are cached)
python src/main.py --predict "COc1cc(C=O)ccc1O"   # top odor descriptors for a SMILES
python src/main.py --dupe "baccarat rouge 540"    # closest perfumes by note structure
```

## Data and license

- **Perfume catalogue:** scraped from [Fragrantica](https://www.fragrantica.com). [`src/build_catalogue.py`](src/build_catalogue.py) builds [`data/perfumes.csv`](data/perfumes.csv) from [`data/fragrantica_cleaned.csv`](data/fragrantica_cleaned.csv) and the raw scrape in [`data/fragrantica_perfumes.csv`](data/fragrantica_perfumes.csv). Every perfume links back to its Fragrantica page.
- **Prices:** [`data/brand_prices.csv`](data/brand_prices.csv) gives a typical retail price per 100 ml for each of 270 houses. These are estimates for the house as a whole, not live prices.
- **Odorant training set:** [`data/odor_molecules.csv`](data/odor_molecules.csv), from OpenPOM. The Leffingwell portion comes with research-use terms.
- **License:** [BUSL-1.1](LICENSE).
