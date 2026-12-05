#!/usr/bin/env bash
# Boot the app image offline with the development CSV and check the shared endpoints.
# Usage: scripts/smoke_test.sh IMAGE [HOST_PORT]   (needs data/nvda.csv: run `dvc pull` first)
set -euo pipefail
IMAGE=$1 PORT=${2:-8000} NAME=nvda-smoke-$$
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
test -f data/nvda.csv || { echo "data/nvda.csv missing (dvc pull)"; exit 1; }
docker run -d --name "$NAME" -p "127.0.0.1:$PORT:8000" -e ROLL_NO=smoke -v "$PWD/data:/data:ro" "$IMAGE" >/dev/null
url=http://127.0.0.1:$PORT
for _ in $(seq 1 45); do
  curl -sf "$url/ready" >/dev/null && break
  sleep 2
done
fail() { echo "SMOKE FAILED: $*"; docker logs "$NAME" 2>&1 | tail -40; exit 1; }
ready=$(curl -sf "$url/ready") || fail "/ready never returned 200: $(curl -s "$url/ready")"
echo "ready: $ready"
grep -q '"model_version":"nvda-v' <<<"$ready" || fail "no serving model"
curl -sf "$url/health" | grep -q '"status":"ok"' || fail "/health"
curl -sf "$url/metrics" | grep -q '^nvda_predictions_total{status="PREDICTED"}' || fail "/metrics"
curl -sf "$url/prediction/latest" | grep -q '"status":"PREDICTED"' || fail "/prediction/latest"
curl -sf "$url/agent/status" | grep -q '"state":"OFFLINE_READY"' || fail "/agent/status"
docker exec "$NAME" make -n train >/dev/null || fail "make train target missing"
echo "smoke test passed"
