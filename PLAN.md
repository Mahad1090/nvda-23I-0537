# PLAN — NVDA Market Intelligence (23I-0537)

## Goal
A self-operating service that predicts P(next close > today's close) for NVDA, submits one decision per replay event, detects drift, retrains behind a quality gate, and is fully observable.

## Architecture (one app container + monitoring)
- `src/data.py` — load CSV/API bars, validate (OHLC rules, duplicates, nulls, negative/fractional volume), canonical SHA-256.
- `src/features.py` — past-only features from returns/ratios (split-invariant): lagged returns, rolling volatility, volume z-score, range.
- `src/train.py` — logistic regression, chronological train/validation split, metrics (Brier, accuracy, balanced accuracy, AUC) vs historical-UP-rate baseline; logs to MLflow; writes model + manifest.
- `src/agent.py` — poller: WAITING/OPEN/CLOSED/FINISHED state machine; fetch → validate → drift check → predict/abstain → submit with durable pending/receipt store; retrain on drift.
- `src/api.py` — FastAPI: `/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`.
- `tests/` — pytest + local mock of the instructor API.
- `compose.yaml` — app, Prometheus, Grafana, Alertmanager (→ Slack); named volumes for evidence/models.

## Key policies (to be justified in DECISIONS.md)
- Drift: KS test on recent vs training return distribution + rolling Brier on matured labels vs baseline.
- Quality gate: candidate must beat baseline Brier on held-out recent window and not be worse than incumbent beyond a tolerance; otherwise reject and keep incumbent.
- Abstain only on invalid/insufficient data or missing model.

## Milestones
1. Plan + repo setup
2. Data validation + DVC snapshots (initial and changed)
3. Features, training, MLflow, manifest
4. Agent + API + mock server
5. Tests
6. Docker/Compose + monitoring + Slack alert
7. GitHub Actions (test, build, publish to GHCR)
8. Docs: README, DECISIONS, submission.json, prompts.jsonl, challenge.md

## Risks
- Development data (2013–2018) is unadjusted for later splits → use scale-free features only.
- Malformed replay bars → validate, keep last valid history, abstain rather than fabricate.
- Weak predictability of daily direction → calibrated probabilities near base rate are acceptable; optimise Brier.

## Evolution
_Changes to this plan are recorded below as they happen._

- Step 2: DVC remote is an in-repo folder (`dvc-storage/`) so a fresh clone can `dvc pull` without credentials. Snapshots: `data-v1` = rows through 2017-02-07 (initial), `data-v2` = full history to 2018-02-07 (new data arrived). Hashes in `evidence/data_manifest.json`. Duplicate dates reject every copy.
- Step 3: plain logistic regression was rejected on data-v1 (holdout Brier 0.2469 vs instructor-style baseline 0.2448). Changed model to `BaselineBlend`: p = w·p_LR + (1−w)·clip(up60), (C, w) chosen by walk-forward CV. Added rule: if a candidate fails and nothing is serving, deploy the baseline-equivalent w=0 model through the same gate (abstaining costs Brier 1). Result: data-v1 → nvda-v1 rejected, nvda-v2 (fallback) promoted; data-v2 → nvda-v3 (w=0.75) promoted, Brier 0.2460 vs baseline 0.2499 and incumbent 0.2499. Edge is calibration, not discrimination (AUC 0.49).
- Step 4: agent + API + mock. Drift thresholds calibrated on dev history (vol ratio >2.0/<0.4, mean-return z >3, log-volume shift >2 SD → ~1 false episode per 141 days; KS dropped as redundant). Fixes found by tests/demo: evidence, submissions and state are namespaced by session (event ids repeat across sessions); non-finite numbers written as null; empty env vars treated as unset; a model trained past `as_of` is never used — the newest earlier promoted model serves that event instead.
- Step 5: audited tests against the five required cases; added envelope contract tests (incl. p=0.5 → DOWN), training chronology, evidence retry/no-retry, CLOSED-phase receipt recovery, retrain crash/rejection, deadline-bounded retries, session mismatch, unattended run loop. A new test exposed that a duplicate date with one malformed copy kept the other copy — now every copy is rejected. 103 tests, 91 % line coverage.
- Step 6: Compose stack: app, MLflow UI, Prometheus, Alertmanager and Grafana, with 6 named volumes. Monitoring ports are bound to localhost, and the Slack webhook is passed only as a compose secret. `make demo` rehearses a replay against the mock in a separate, throw-away compose project, so demo models never serve the real replay. Audit fixes: an instructor `.env` without DATA_MODE but with credentials now means replay; `make train` uses the visible replay history in replay; the agent reloads models promoted by another process; training is serialised by a file lock; JSON artifacts are written 0644 (mkstemp's 0600 broke the non-root container). Prompt-log timestamps corrected from the session transcript.
- Step 7: a single CI workflow. The test job runs the suite with DVC data, coverage and monitoring-config checks. The image job builds, smoke-tests the image standalone, then publishes to GHCR using only the built-in token, on main and `v*` tags (tags `sha-<short>`, `latest`, semver). The smoke test showed the image needed its own container-path defaults to run outside Compose.
- Step 8 and the lab request: the instructor asked for a live Azure URL with a popup for their API URL. `GET /` plus `POST /connect` switch the running agent to replay mode against the entered URL. The app is deployed on Azure Container Apps from the GHCR image; this is a single replica because agent state lives in one process. README, DECISIONS, submission.json and a challenge.md placeholder are written.
