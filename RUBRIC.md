# Rubric self-check: 23I-0537 (against the open-lab README rubric)

Status as of the submitted commit `d5f003c`, plus the post-freeze bonus branch `k8s-bonus`. ✅ demonstrated with evidence · ⏳ happens at the live replay.

| Criterion (marks) | Sub-criterion | Status | Evidence |
|---|---|---|---|
| **Planning & process (10)** | Initial plan in Git history (3) | ✅ | `PLAN.md` in commit `0927b92` (2nd commit), Evolution section per step |
| | Justified decisions/risks (3) | ✅ | `DECISIONS.md` (model, gate, drift thresholds, risks, debugging log) |
| | Incremental development & debugging (2) | ✅ | 46 small commits; fixes logged in PLAN.md Evolution and `prompts.jsonl` decisions |
| | Individualized exercise (2) | ✅ | `challenge.md`: what the model predicted and why, with feature contributions; live Azure deployment |
| **Data pipeline & versioning (10)** | Ingestion/normalization (3) | ✅ | `src/data.py` (`load_csv`, typed parsing, sorting, canonical SHA-256 per spec) |
| | Validation (4) | ✅ | null/NaN/bool/negative/fractional volume/OHLC/date/duplicates (every copy rejected); `tests/test_data.py`, `test_contract.py` |
| | Reproducible DVC versions (3) | ✅ | `data/nvda.csv.dvc`, in-repo remote `dvc-storage/`, tags `data-v1`, `data-v2`, hashes in `evidence/data_manifest.json`; CI does `dvc pull` |
| **ML design & evaluation (15)** | Chronological leakage-safe design (5) | ✅ | past-only features, last row unlabelled, walk-forward CV, chronological holdout, `trained_through ≤ as_of` enforced (`load_eligible`); tests in `test_features.py`, `test_model.py`, `test_contract.py` |
| | Justified model selection & out-of-sample evaluation (4) | ✅ | (C, w) by 5-fold walk-forward CV; holdout Brier 0.2460 vs baseline 0.2499, accuracy, balanced accuracy, AUC in `evidence/model_manifest.json`; rationale in DECISIONS.md |
| | Valid predictions & held-out replay skill (6) | ⏳ | contract-valid envelopes proven by tests, Compose demo and the Azure live test; skill is scored at the instructor replay |
| **Experiment/model lifecycle (10)** | MLflow real runs & lineage (4) | ✅ | runs for nvda-v1/v2/v3 with params, metrics, data version, git SHA, artifacts; export `evidence/mlflow_runs.jsonl`; MLflow UI in Compose |
| | Reloadable versioned model (3) | ✅ | immutable `models/nvda-vN` + SHA-256 verified load; reload after restart and after external promotion (tested) |
| | Explicit promotion/rollback gate (3) | ✅ | `quality_gate` in `src/train.py`; `registry.promote/reject/rollback`, SHA fallback; tests in `test_model.py` |
| **DevOps & deployment (15)** | Compose boot/network/persistence (6) | ✅ | `compose.yaml` (app, MLflow, Prometheus, Alertmanager, Grafana), 6 named volumes survive `down`/`up`, healthchecks |
| | GitHub Actions tests + build (5) | ✅ | `.github/workflows/ci.yml`; green on `d5f003c` |
| | Versioned image publication (2) | ✅ | `ghcr.io/mahad1090/nvda-23i-0537` tags `sha-*`, `latest`, `0.7.0` (public, anonymous pull verified) |
| | Config/secret hygiene (2) | ✅ | `.env` untracked; Slack webhook only as compose secret; no registry secret (built-in token); monitoring ports on localhost |
| **AI agent & orchestration (15)** | Autonomous decisions with traces (6) | ✅ | WAITING/OPEN/CLOSED/FINISHED loop; `agent_events.jsonl` (`evidence/demo_replay/`) |
| | Authenticated submissions & idempotence (5) | ✅ | bearer token, payload persisted before send, identical retries, receipt recovery after restart/close (tests) |
| | Central evidence delivery & replay completion (4) | ✅ | outbox with retries; 34/34 envelopes in the demo, 15 in the Azure live test; FINISHED reached |
| **Monitoring & adaptation (15)** | Prometheus metrics & Grafana panels (4) | ✅ | required metrics + extras; 16-panel provisioned dashboard; all queries verified; `evidence/grafana_dashboard.png` |
| | Alertmanager→Slack (3) | ✅ | `evidence/alerts/slack_delivery.json` (2 sent, 0 failed), `slack_alert.png` |
| | Drift detection & automatic trigger (4) | ✅ | `src/drift.py` calibrated thresholds; demo evt-0005 DETECTED → RETRAIN_REQUESTED |
| | Automatic retraining, gate, deployment, fallback (4) | ✅ | demo: TRAIN → QUALITY_CHECK → PROMOTE nvda-v4 served at evt-0006; rejection + blocked + crash paths tested |
| **Testing (5)** | Meaningful tests for the required cases (4) | ✅ | 108 tests mapped to the five cases in README |
| | Passing suite on fresh build (1) | ✅ | CI fresh build + `make test` inside the container |
| **AI prompt quality (5)** | Decomposed, constrained, iterative, verified, traceable (5) | ✅ | `prompts.jsonl` P001–P016 with decisions, verification and evidence refs; reflection P017 (bonus branch) |
| **Bonus (5)** | Kubernetes deployment (3) + scaling (2) | ✅ / branch | `k8s/` on `k8s-bonus`: probes, PVCs, single-replica agent, HPA 1→3; `evidence/k8s/` |
