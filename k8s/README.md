# Kubernetes bonus (kind / Minikube)

```bash
dvc pull && k8s/demo.sh          # kind cluster "nvda", deploy, probes, HPA scaling under load
kind delete cluster --name nvda  # clean up
```
- **`nvda-agent`:** the replay agent. It runs exactly 1 replica with the `Recreate` strategy, because only one process may own a session's decisions, evidence and models. It has PVCs for `/evidence` and `/models` (an initContainer hands them to uid 10001), the dev CSV from a ConfigMap, and startup, liveness (`/health`) and readiness (`/ready`) probes. For replay, set `DATA_MODE`, `MARKET_API_URL` and `SESSION_ID` in the `nvda-config` ConfigMap, and put `MARKET_API_TOKEN` in a `nvda-credentials` Secret, which is never committed.
- **`nvda-api`:** stateless offline API replicas behind a Service, scaled by an HPA (1–3 pods at 50% CPU). They are safe to scale because offline mode never submits.

Evidence (2026-12-05, kind v0.33):
- `evidence/k8s/probes.txt`: both pods Ready, probe definitions, `/ready` = 200 for both Services.
- `evidence/k8s/scaling.txt`: under load, CPU went from 4% to 474% of request and the HPA scaled 1 → 3 ("SuccessfulRescale New size: 3"). After the load stopped it scaled back to 1 ("New size: 1; All metrics below target").
