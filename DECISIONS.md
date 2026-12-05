# DECISIONS: 23I-0537

## Model
- **Chosen:** `BaselineBlend`, p = w·LogReg(11 scale-free past-only features) + (1−w)·clip(60-day UP rate, 0.05, 0.95). (C, w) are chosen jointly by 5-fold walk-forward CV on the oldest 80%; the newest 20% (≥ 60 rows) is a holdout never used for selection.
- **Why:** plain logistic regression lost to the instructor-style baseline on data-v1 (Brier 0.2469 vs 0.2448), because daily direction is nearly unpredictable. Shrinking toward the baseline lets the model keep the baseline's calibration and add signal only when CV supports it. On data-v2: nvda-v3 (w = 0.75) holdout Brier 0.2460 vs baseline 0.2499 (`evidence/model_manifest.json`).
- **Rejected alternatives:**
  - gradient boosting: overfits about 1000 rows, gains nothing on Brier;
  - price-level features: the data is unadjusted across later splits;
  - KS tests for drift: redundant with the volatility/mean statistics and too sensitive to autocorrelation.
- **Fallback:** if a candidate fails and nothing is serving, the w = 0 baseline-equivalent model goes through the same gate (abstaining costs Brier 1). This is how nvda-v1 was rejected and nvda-v2 deployed.

## Quality gate (src/train.py, frozen)
- **Checks:**
  - holdout ≥ 60 rows;
  - probabilities finite and in [0, 1];
  - holdout Brier ≤ baseline Brier;
  - Brier ≤ incumbent + 0.002 on comparable rows (only when ≥ 60 rows lie after the incumbent's cutoff, so the incumbent is never scored in-sample).
- **Outcome:** pass → refit on all rows, register (SHA-256), promote, verify it is serving. Fail → reject, incumbent keeps serving.
- **Training minimum:** `MIN_LABELED_ROWS = 300`; below it the attempt is recorded as BLOCKED and retried automatically on later events.

## Drift and bias (src/drift.py, frozen)
- **Data drift:** last 20 sessions vs the previous 250: volatility ratio > 2.0 or < 0.4, mean-return z > 3, or log-volume shift > 2 SD.
- **Performance drift:** on ≥ 15 matured predictions over the last 20: Brier worse than the baseline by 0.05, or |mean p − UP rate| > 0.25.
- **Calibration:** thresholds were calibrated on the 2013–2018 history to about 1 false episode per 141 sessions. A 3× volatility shift is detected within about 5 sessions, a 2× shift once it fills the 20-day window.
- **Response:** a new episode (not every drifted event) triggers exactly one retrain. Malformed rows are treated as data quality (INVALID_DATA), not drift.

## Operations
- **Idempotency:** the payload is persisted before sending; transient errors are retried with the identical payload until deadline − 2 s; 401/403/409/422 are not retried blindly; receipts are stored. State is namespaced by session.
- **Model use:** a model trained past `as_of` is never used; the newest earlier promoted model serves instead.
- **Secrets:** the Slack webhook is passed only as a compose secret to Alertmanager. No registry secret is needed: CI uses the built-in `GITHUB_TOKEN`.

## Risks and debugging log (details in PLAN.md Evolution and prompts.jsonl)
- **Duplicates:** a duplicate date with one malformed copy kept the other copy; now every copy is rejected.
- **Non-finite values:** NaN/inf statistics would crash strict-JSON writes; they are now written as null.
- **Permissions:** mkstemp wrote registry JSON as 0600, unreadable by the container user; now 0644.
- **Replay with a short .env:** an instructor .env without DATA_MODE would have run offline; now replay is inferred from the credentials.
- **`make train` in replay** bypassed the visible history; fixed. A manual promotion is reloaded by the running agent; training is serialised by a file lock.
- **Standalone image:** it needed container-path defaults to run outside Compose (found by the CI smoke test).
