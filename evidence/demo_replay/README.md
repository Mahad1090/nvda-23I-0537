# Containerised replay rehearsal (`make demo`)

Copied from the `nvda-demo` compose project's evidence volume after a run on 2026-12-05 against the local mock
(`src/mock_server.py`, session `demo-01`, 6 events, volatility ×4 from evt-0002, null close at evt-0004).
Synthetic data, not the instructor API: it shows the deployed behaviour, not forecasting skill.

- evt-0004: ABSTAINED `INVALID_DATA`, raising the `NvdaDataValidationFailures` alert, delivered to Slack (`../alerts/slack_delivery.json`, screenshot `../alerts/slack_alert.png`).
- evt-0005: drift detected, then RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK and PROMOTE (`nvda-v4`, serving from evt-0006), raising the `NvdaDriftDetected` alert.
- Every event: one accepted submission; all central evidence envelopes acknowledged (`agent_receipts.jsonl`).

The demo volumes are deleted by `make demo-down`, so demo models never serve the real replay.
- Dashboard during this run: `../grafana_dashboard.png`.
