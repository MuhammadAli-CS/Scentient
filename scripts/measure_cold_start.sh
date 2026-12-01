#!/usr/bin/env sh
# Restart the API container N times and time how long until /health answers.
# Also prints the app's own startup time (catalogue + TF-IDF + dupe finder + model load), from /health.
#   scripts/measure_cold_start.sh [N]
set -eu
N=${1:-5}
cd "$(dirname "$0")/.."
for i in $(seq 1 "$N"); do
  docker compose stop -t 5 api >/dev/null 2>&1
  start=$(date +%s.%N)
  docker compose start api >/dev/null 2>&1
  until curl -sf localhost:8000/health >/dev/null 2>&1; do sleep 0.1; done
  end=$(date +%s.%N)
  app=$(curl -s localhost:8000/health | python3 -c "import json,sys; print(json.load(sys.stdin)['startup_seconds'])")
  printf "run %s: container start -> healthy %.2f s (app startup %s s)\n" "$i" "$(echo "$end - $start" | bc)" "$app"
done
