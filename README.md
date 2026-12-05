# NVDA Market Intelligence: 23I-0537

[![ci](https://github.com/Mahad1090/nvda-23I-0537/actions/workflows/ci.yml/badge.svg)](https://github.com/Mahad1090/nvda-23I-0537/actions/workflows/ci.yml)

A self-operating service that predicts **P(next NVDA close > current close)**. For every replay event it fetches bars from the instructor API, validates them, checks for drift, predicts or abstains, and submits exactly one decision with a receipt. Drift triggers automatic retraining behind a fixed quality gate. Everything is observable (Prometheus, Grafana, Alertmanager → Slack) and versioned (DVC, MLflow, model registry, GHCR image).

**Live deployment (Azure Container Apps):** https://nvda-23i-0537.wittywave-48e89af7.centralindia.azurecontainerapps.io
Open it, enter the instructor API URL in the popup (plus token and session ID if given; the session is read from the server if left empty), and the agent starts polling and submitting by itself.
**Image:** `ghcr.io/mahad1090/nvda-23i-0537` (tags `latest`, `sha-<commit>`, `0.7.0`).

## Start
```bash
cp .env.example .env            # set ROLL_NO; for replay also MARKET_API_URL, MARKET_API_TOKEN, SESSION_ID
pip install -r requirements-dev.txt && dvc pull   # development CSV -> data/nvda.csv (in-repo DVC remote)
docker compose up --build -d    # app :8000, Grafana :3000, Prometheus :9090, Alertmanager :9093, MLflow :5000
```
- **Offline** (`DATA_MODE=offline`, default): needs no credentials and never calls the instructor API.
- **Replay:** set `DATA_MODE=replay` with URL, token and session; this is a configuration-only switch. If DATA_MODE is unset and all three credentials are present, the app runs in replay mode. Missing credentials are rejected clearly (`/ready` returns 503 with the reason).
- The agent starts automatically with the container.
- **Persistent state** lives in named volumes `evidence`, `models`, `mlruns`, `prometheus-data`, `grafana-data` and `alertmanager-data`; `docker compose down` keeps them.
- The app can be pointed at an instructor URL at runtime from the page at `/` (`POST /connect`). Set `CONNECT_KEY` to require an access key.
- **Rehearsal:** `make demo` runs a full replay against the local mock (malformed bar + volatility shift → alerts to Slack) in a separate, throw-away compose project; `make demo-down` removes it.

| Endpoint (port 8000) | Purpose |
|---|---|
| `GET /health` | process alive, `{status, roll_no}` |
| `GET /ready` | 200 when a model is loaded and evidence is writable, else 503 with a reason |
| `GET /prediction/latest` | last attempted envelope (404 before the first) |
| `GET /metrics` | Prometheus exposition (`nvda_predictions_total`, `nvda_data_validation_failures_total`, `nvda_drift_detected`, `nvda_model_retrains_total`, `nvda_prediction_latency_seconds`, `nvda_submission_failures_total`, plus extras) |
| `GET /agent/status` | state, phase, last event, model version, drift, last receipt |

## Test
```bash
make test                         # host: 108 tests
docker compose exec app make test # inside the deployment (CSV mounted at /data)
```
CI (`.github/workflows/ci.yml`) runs on every push:
- the tests with DVC data and coverage (91%);
- `docker compose config`, `promtool` rule unit tests and `amtool`;
- an image build and a standalone smoke test of the image.

It then publishes to GHCR on `main` and `v*` tags using only the built-in `GITHUB_TOKEN`.

| Required case | Tests |
|---|---|
| Data quality | `tests/test_data.py` (null, negative and fractional volume, bad OHLC, NaN, bool, invalid date), `test_contract.py` (NaN → null hash + INVALID_DATA) |
| Date/label leakage | `tests/test_features.py` (future rows cannot change past features/labels), `test_model.py` (training chronology, `trained_through`), `test_contract.py` (model trained past as_of never used) |
| Prediction contract | `tests/test_contract.py` (16 keys, types, p = 0.5 → DOWN, abstention nulls, strict JSON), mock server enforces the contract in `test_agent.py` |
| Duplicates | duplicate dates reject every copy, duplicate as_of → INVALID_DATA, idempotent resend and receipt recovery after restart/close |
| Promotion/fallback | `tests/test_model.py` (gate pass/reject, baseline fallback, tamper → SHA fallback, rollback, cross-process lock), `test_agent.py` (drift → retrain → promote/reject, blocked retrain resumes, external promotion reloaded) |

## Train
```bash
make train                          # host, on data/nvda.csv
docker compose exec app make train  # deployment: dev CSV offline, currently visible replay history in replay
```
Each run validates the data, selects (C, w) by 5-fold walk-forward CV and evaluates on the most recent 20% (never used for selection). It then gates the candidate, registers an immutable version (SHA-256) and logs to MLflow (params, metrics, data version, artifacts, registered model `nvda-direction` with alias `serving`). Finally it promotes or rejects. The serving model is described in `evidence/model_manifest.json`.

Manual rollback to the previous verified promoted model (recorded in the registry history; a running replay agent reloads it on its next poll):
```bash
docker compose exec app python -c "from src import registry; print(registry.rollback('manual rollback'))"
```

## Architecture
```
instructor API ──GET /v1/session, /v1/bars──► agent (src/agent.py) ──POST /v1/predictions, /v1/agent-events──► instructor API
                                         │ validate (src/data.py) → features (src/features.py)
                                         │ drift (src/drift.py) → predict/abstain (src/model.py, registry.py)
                                         │ drift episode → retrain (src/train.py) → quality gate → promote/reject
FastAPI (src/api.py) ── /health /ready /prediction/latest /metrics /agent/status /connect
Prometheus ◄── /metrics ── alerts (monitoring/prometheus/alerts.yml) ──► Alertmanager ──► Slack
Grafana: provisioned dashboard (monitoring/grafana)     MLflow UI: runs in the mlruns volume
DVC: data/nvda.csv (data-v1, data-v2)  ·  evidence/: manifests, MLflow export, alert and demo evidence
```
- **Model:** `BaselineBlend` (p = w·logistic regression + (1−w)·clipped 60-day up-rate) over 11 scale-free, past-only features. It beats the instructor-style baseline on the holdout: Brier 0.2460 vs 0.2499 (`evidence/model_manifest.json`).
- **Abstention:** only for invalid or insufficient data, or a missing model.
- **Submissions:** persisted before sending, retried identically within the deadline, receipts stored.
- **Drift:** volatility ratio, mean-return z-score, log-volume shift, and rolling Brier/bias on matured outcomes. A new episode triggers exactly one retrain.
- **Gate:** not worse than the baseline on the holdout, and not worse than the incumbent beyond 0.002 on comparable rows.
- **Fixed in code:** all thresholds are in `src/drift.py` and `src/train.py`; runtime config cannot change them. The rationale is in [DECISIONS.md](DECISIONS.md).

## Limitations
- Daily direction is close to unpredictable. The model's edge is calibration (AUC ≈ 0.49), so expect Brier only slightly better than the baseline.
- The development data (2013–2018) is not split-adjusted for later years, so only scale-free features are used.
- The Azure deployment uses container storage (evidence resets if Azure restarts the container) and runs with no monitoring stack; the full persistent stack is the Compose deployment.
- The drift detector needs about 20 sessions to confirm a 2× volatility shift (a 3× shift is caught within about 5).
- Single process, single replica by design: the agent's state and metrics live in one process.

## Repository map
`PLAN.md` plan and evolution · `DECISIONS.md` alternatives, risks, policy · `challenge.md` individual exercise · `prompts.jsonl` AI log · `submission.json` artifact locations · `evidence/` manifests, MLflow export, Slack/Grafana evidence, demo replay trace.
