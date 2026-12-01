[![License: BUSL-1.1](https://img.shields.io/badge/license-BUSL--1.1-blue.svg)](./LICENSE)
[![CI](https://github.com/MuhammadAli-CS/Scentient/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhammadAli-CS/Scentient/actions/workflows/ci.yml)

# Scentient

Explore 24,063 Fragrantica perfumes, find cheaper alternatives by note structure, and predict how a molecule smells from its structure.

The repository holds two versions:

- **v2, a web service.** It has a FastAPI backend, Postgres, and a React + TypeScript frontend, packaged with Docker. Tests and CI run on every pull request, and the AWS deployment is defined as code.
- **v1, a Streamlit app.** It is [`app.py`](app.py), still running on Streamlit Community Cloud until v2 is live.

Both share the ML code in [`src/`](src/), which v2 wraps without changing it.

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
| `GET /perfumes` | Filters the catalogue in SQL by note, house, rating and audience, with pagination and sorting. |
| `GET /search?notes=` | Ranks perfumes by TF-IDF similarity to a list of notes and accords. |
| `GET /perfumes/{id}/alternatives` | Runs the dupe finder: rarity-weighted, aware of note layers, with flankers penalized. |
| `GET /perfumes/match?q=` | Resolves a typed name, tolerating typos and shorthand ("dior savage", "br540"). |
| `POST /predict` | Predicts the odor family and class probabilities for a SMILES string. An unparseable SMILES returns 422. |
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
| `GET /search` | no cache | 20 | 59.1 ms | 80.0 ms | 94.3 ms | 328 | 0% |
| `GET /search` | no cache | 50 | 94.9 ms | 130.4 ms | 182.8 ms | 508 | 0% |
| `GET /search` | cache, hot queries | 20 | 12.5 ms | 17.7 ms | 21.2 ms | 1,516 | 0% |
| `GET /perfumes/{id}/alternatives` | original row-loop scorer, no cache | 20 | 16,110 ms | 19,928 ms | 20,420 ms | 1.2 | 0% |
| `GET /perfumes/{id}/alternatives` | vectorized scorer, no cache | 20 | 192.7 ms | 299.4 ms | 352.3 ms | 101 | 0% |
| `GET /perfumes/{id}/alternatives` | vectorized, cache, hot queries | 20 | 16.3 ms | 26.2 ms | 31.7 ms | 1,177 | 0% |
| `POST /predict` | no cache | 20 | 1,127 ms | 2,703 ms | 2,825 ms | 11.8 | 0% |
| `POST /predict` | cache, hot queries | 20 | 16.9 ms | 25.7 ms | 31.0 ms | 1,123 | 0% |

Each user picks an input at random for every request, from a fixed set for each endpoint:
- **Search:** 40 note queries.
- **Alternatives:** the 200 most-rated perfumes.
- **Predict:** 20 molecules.

"Hot queries" means the cache was warm. Every input repeats, so after the warm-up almost every request is a hit; for search, 56,262 hits against 46 misses on the worker that answered `/metrics`. The no-cache rows show the cost of a query nobody has made before.

### Faster dupe finder

The dupe finder used to score all 24,063 perfumes in a Python row loop. It now does the same arithmetic with sparse matrices.

| | Mean time per call |
| --- | ---: |
| Original row loop | 1,180 ms |
| Vectorized | 14 ms |

The rankings are unchanged:
- **Full catalogue:** 15 of 15 base perfumes give identical top-50 lists and similarities. Reproduce with `python backend/scripts/bench_dupe_finder.py`.
- **Test suite:** a test compares the two on 45 base perfumes. The original loop lives on in [`backend/tests/test_dupe_finder.py`](backend/tests/test_dupe_finder.py) as the reference.

### Postgres indexes

Medians of 20 `EXPLAIN ANALYZE` runs over 24,063 rows, with index scans allowed and then disabled. Run with `python backend/scripts/bench_indexes.py`.

| Filter | Index used | Sequential scan |
| --- | ---: | ---: |
| Note contains "oud" (trigram GIN index) | 3.01 ms | 26.99 ms |
| House contains "tom ford" (trigram GIN index) | 0.21 ms | 9.55 ms |
| Note "vanilla", women, rating ≥ 4, top 20 by rating count | 0.38 ms | 25.04 ms |

### Cold start

Five restarts of the API container, timed until `/health` answers. Run with `scripts/measure_cold_start.sh 5`.

| | Median |
| --- | ---: |
| Container start to healthy | 7.96 s |
| App startup inside that | 4.42 s |

App startup means reading the catalogue from Postgres, building the TF-IDF index and dupe finder, loading the model, and warming up the descriptor calculator.

### Tests and coverage

| Suite | Tests | Line coverage | Command |
| --- | ---: | ---: | --- |
| Backend (pytest, on Postgres in CI) | 61 | 96% | `cd backend && pytest` |
| Frontend (Vitest) | 23 | 93.8% | `cd web && npm run coverage` |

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

The model is unchanged from v1:
- **Pipeline:** RDKit parses the SMILES and Mordred computes 1,613 descriptors. Descriptors correlated above |r| > 0.95 are pruned, and mutual information keeps the top 250.
- **Classifier:** a random forest with 300 trees.
- **Training data:** 93 labelled odorants in 11 odor families.
- **Accuracy:** 5-fold cross-validation gives 0.634, against 0.091 chance. Details are in [`models/metrics.json`](models/metrics.json), and `/model/metrics` serves them with an artifact hash.

```sh
python src/main.py --train | --predict "COc1cc(C=O)ccc1O" | --dupe "baccarat rouge 540"
```

## Data and license

- **Perfume catalogue:** scraped from [Fragrantica](https://www.fragrantica.com), in [`data/fragrantica_cleaned.csv`](data/fragrantica_cleaned.csv). Every perfume links back to its Fragrantica page.
- **Odorant training set:** [`data/sample_smiles.csv`](data/sample_smiles.csv) and [`data/odor_labels.csv`](data/odor_labels.csv).
- **License:** [BUSL-1.1](LICENSE).
