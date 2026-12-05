#!/usr/bin/env bash
# Create a kind cluster, deploy, prove probes, then demonstrate HPA scaling under load.
# Usage: k8s/demo.sh   (needs docker, kind, kubectl, and data/nvda.csv from `dvc pull`)
set -euo pipefail
cd "$(dirname "$0")/.."
IMG=ghcr.io/mahad1090/nvda-23i-0537:sha-c722afc
OUT=evidence/k8s; mkdir -p "$OUT"
kind get clusters | grep -qx nvda || kind create cluster --name nvda --wait 120s
kubectl config use-context kind-nvda
docker image inspect "$IMG" >/dev/null 2>&1 || docker pull "$IMG"
kind load docker-image "$IMG" --name nvda
# metrics-server for the HPA (kind kubelets use self-signed certs)
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/download/v0.7.2/components.yaml
kubectl -n kube-system patch deployment metrics-server --type=json \
  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]' || true
kubectl apply -f k8s/app.yaml
kubectl -n nvda create configmap nvda-config --from-literal=ROLL_NO="${ROLL_NO:-23I-0537}" \
  --from-literal=DATA_MODE=offline --dry-run=client -o yaml | kubectl apply -f -
kubectl -n nvda create configmap nvda-data --from-file=nvda.csv=data/nvda.csv --dry-run=client -o yaml | kubectl apply -f -
kubectl -n nvda rollout status deploy/nvda-agent --timeout=300s
kubectl -n nvda rollout status deploy/nvda-api --timeout=300s
kubectl -n kube-system rollout status deploy/metrics-server --timeout=180s
{ echo "# probes and readiness $(date -u +%FT%TZ)"; kubectl -n nvda get pods -o wide
  kubectl -n nvda describe deploy nvda-agent | grep -E "Liveness|Readiness|Startup|Replicas"
  kubectl -n nvda run curl --rm -i --restart=Never --image=curlimages/curl:8.11.1 -- \
    sh -c 'curl -s nvda-agent:8000/ready; echo; curl -s nvda-api:8000/ready; echo'; } | tee "$OUT/probes.txt"
# load: 4 clients hammer /metrics and /prediction/latest for 3 minutes
kubectl -n nvda delete pod load --ignore-not-found
kubectl -n nvda run load --restart=Never --image=curlimages/curl:8.11.1 -- \
  sh -c 'end=$(( $(date +%s) + 180 )); for i in 1 2 3 4; do (while [ $(date +%s) -lt $end ]; do curl -s nvda-api:8000/metrics >/dev/null; curl -s nvda-api:8000/prediction/latest >/dev/null; done) & done; wait'
{ echo "# HPA scaling under load $(date -u +%FT%TZ)"
  for i in $(seq 1 30); do echo "--- t=$((i*10))s"; kubectl -n nvda get hpa nvda-api --no-headers; kubectl -n nvda get deploy nvda-api --no-headers; sleep 10; done
  kubectl -n nvda describe hpa nvda-api | sed -n '/Events/,$p'; } | tee "$OUT/scaling.txt"
echo "demo complete; evidence in $OUT/"
