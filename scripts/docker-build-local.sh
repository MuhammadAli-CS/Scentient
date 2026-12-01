#!/usr/bin/env sh
# Build the images in an environment whose outbound HTTPS goes through a proxy with its own CA.
# Elsewhere (CI, a laptop), plain `docker compose build` is enough.
set -eu
CA="${EXTRA_CA:-/root/.ccr/ca-bundle.crt}"
ARGS="--network host"
[ -n "${HTTPS_PROXY:-}" ] && ARGS="$ARGS --build-arg HTTPS_PROXY=$HTTPS_PROXY --build-arg HTTP_PROXY=${HTTP_PROXY:-$HTTPS_PROXY}"
[ -f "$CA" ] && ARGS="$ARGS --secret id=extra_ca,src=$CA"
cd "$(dirname "$0")/.."
docker build $ARGS -f backend/Dockerfile -t scentient-api:local .
if [ -f web/Dockerfile ]; then docker build $ARGS -t scentient-web:local web; fi
