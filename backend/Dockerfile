# Build context: repository root (the API imports ../src and loads ../models).
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
# The optional `extra_ca` secret lets builds behind a TLS-inspecting proxy trust it; CI doesn't need it.
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -f /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi; \
    pip install -r backend/requirements.txt

COPY src/ src/
COPY models/ models/
COPY data/perfumes.csv data/brand_prices.csv data/odor_molecules.csv data/
COPY backend/scentient_api/ backend/scentient_api/
COPY backend/scripts/ backend/scripts/

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app
WORKDIR /app/backend

ENV SCENTIENT_SRC_DIR=/app/src \
    SCENTIENT_MODELS_DIR=/app/models \
    SCENTIENT_ODOR_CSV=/app/data/odor_molecules.csv \
    WEB_CONCURRENCY=2 \
    PORT=8000

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=2)"

CMD ["sh", "-c", "exec uvicorn scentient_api.main:create_app --factory --host 0.0.0.0 --port ${PORT} --workers ${WEB_CONCURRENCY} --no-access-log"]
