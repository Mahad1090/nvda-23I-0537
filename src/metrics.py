"""Prometheus metrics. Required names first; every label set is pre-initialised so it shows before events."""
from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS = Counter("nvda_predictions_total", "Prediction records accepted by the central API", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total", "Distinct invalid bars observed")
DRIFT = Gauge("nvda_drift_detected", "1 if the latest drift check detected drift")
RETRAINS = Counter("nvda_model_retrains_total", "Completed retraining attempts by outcome", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing time from fetch to submission result",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 90))
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed prediction submission attempts")

RETRAIN_BLOCKED = Counter("nvda_retrain_blocked_total", "Retraining attempts blocked by insufficient data")
DRIFT_STAT = Gauge("nvda_drift_statistic", "Latest drift statistics", ["name"])
MODEL_INFO = Gauge("nvda_model_info", "Serving model (value 1)", ["version"])
LAST_PROB = Gauge("nvda_last_probability_up", "Latest submitted probability_up (NaN if abstained)")
MATURED = Gauge("nvda_matured_predictions", "Predictions whose outcome is known")
ROLLING_BRIER = Gauge("nvda_rolling_brier", "Brier score over matured predictions", ["kind"])
EVIDENCE_PENDING = Gauge("nvda_evidence_pending", "Central evidence envelopes not yet acknowledged")
EVIDENCE_FAILURES = Counter("nvda_evidence_failures_total", "Failed central evidence delivery attempts")
READY = Gauge("nvda_ready", "1 if the service is ready to predict")
EVENTS = Counter("nvda_events_processed_total", "Events with a final decision", ["status"])

for s in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(s)
    EVENTS.labels(s)
for o in ("promoted", "rejected", "failed"):
    RETRAINS.labels(o)
for n in ("vol_ratio", "mean_z", "volume_shift"):
    DRIFT_STAT.labels(n)
for k in ("model", "baseline"):
    ROLLING_BRIER.labels(k)


def set_model(version):
    MODEL_INFO.clear()
    if version:
        MODEL_INFO.labels(version).set(1)
