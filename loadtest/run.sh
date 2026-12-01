#!/usr/bin/env sh
# Usage: loadtest/run.sh LABEL ENDPOINT VUS DURATION [BASE_URL]
# Runs a 15 s warm-up (not recorded), then the measured run; writes loadtest/results/LABEL.json.
set -eu
LABEL=$1; ENDPOINT=$2; VUS=$3; DURATION=$4; BASE_URL=${5:-http://localhost:8000}
cd "$(dirname "$0")"
K6="docker run --rm -i --network host --user $(id -u):$(id -g) -v $PWD:/work -w /work grafana/k6:2.4.0"
$K6 run -q -e ENDPOINT="$ENDPOINT" -e VUS="$VUS" -e DURATION=15s -e BASE_URL="$BASE_URL" k6.js >/dev/null 2>&1 || true
$K6 run -q -e ENDPOINT="$ENDPOINT" -e VUS="$VUS" -e DURATION="$DURATION" -e BASE_URL="$BASE_URL" \
  --summary-export "results/$LABEL.json" k6.js >/dev/null || true
python3 - "$LABEL" "$ENDPOINT" "$VUS" "$DURATION" <<'PY'
import json, sys
label, endpoint, vus, duration = sys.argv[1:]
m = json.load(open(f"results/{label}.json"))["metrics"]
d, reqs, failed = m["http_req_duration"], m["http_reqs"], m["http_req_failed"]
print(f"{label:28s} {endpoint:12s} vus={vus:>3} {duration:>4}  p50={d['med']:8.1f} ms  p95={d['p(95)']:8.1f} ms  "
      f"p99={d['p(99)']:8.1f} ms  rps={reqs['rate']:7.1f}  errors={failed['value']:.2%}  n={reqs['count']}")
PY
