import time

import pytest
from fastapi.testclient import TestClient

from src.api import create_app

REQUIRED_METRICS = ['nvda_predictions_total{status="PREDICTED"}', 'nvda_predictions_total{status="ABSTAINED"}',
                    "nvda_data_validation_failures_total", "nvda_drift_detected",
                    'nvda_model_retrains_total{outcome="promoted"}', 'nvda_model_retrains_total{outcome="rejected"}',
                    'nvda_model_retrains_total{outcome="failed"}', "nvda_prediction_latency_seconds_bucket",
                    "nvda_submission_failures_total"]
STATUS_KEYS = {"roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected",
               "last_receipt_id"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k, v in {"ROLL_NO": "23I-0537", "EVIDENCE_PATH": str(tmp_path / "ev"), "MODEL_DIR": str(tmp_path / "m"),
                 "DATASET_PATH": "data/nvda.csv", "DATA_MODE": "offline"}.items():
        monkeypatch.setenv(k, v)
    for k in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def wait_for(c, path, code, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        r = c.get(path)
        if r.status_code == code:
            return r
        time.sleep(0.1)
    raise AssertionError(f"{path} never returned {code}: {r.status_code} {r.text}")


def test_offline_endpoints(env):
    with TestClient(create_app()) as c:
        assert c.get("/health").json() == {"status": "ok", "roll_no": "23I-0537"}
        r = wait_for(c, "/prediction/latest", 200)
        assert r.json()["status"] == "PREDICTED" and r.json()["event_id"] is None
        rd = wait_for(c, "/ready", 200).json()
        assert rd["ready"] is True and rd["model_version"]
        st = c.get("/agent/status").json()
        assert STATUS_KEYS <= set(st) and st["state"] == "OFFLINE_READY" and st["roll_no"] == "23I-0537"
        text = c.get("/metrics").text
        assert all(m in text for m in REQUIRED_METRICS)


def test_replay_without_credentials_is_rejected_clearly(env):
    env.setenv("DATA_MODE", "replay")
    with TestClient(create_app()) as c:
        assert c.get("/health").status_code == 200
        r = c.get("/ready")
        assert r.status_code == 503 and "MARKET_API_URL, MARKET_API_TOKEN, SESSION_ID" in r.json()["reason"]
        st = c.get("/agent/status").json()
        assert STATUS_KEYS <= set(st) and st["state"] == "CONFIG_ERROR"
        assert c.get("/prediction/latest").status_code == 404
        text = c.get("/metrics").text
        assert all(m in text for m in REQUIRED_METRICS)  # monitoring works before any event


def test_home_page_and_connect_with_only_a_url(env, tmp_path):
    from src.mock_server import MockMarket
    from tests.test_agent import TOKEN, native_bars, serve
    server, url = serve(MockMarket(native_bars(), 790, TOKEN, "23I-0537", "sess-x"))
    try:
        with TestClient(create_app()) as c:
            assert "Instructor API URL" in c.get("/").text
            assert c.post("/connect", json={"url": "not a url"}).status_code == 400
            r = c.post("/connect", json={"url": url + "/v1", "token": TOKEN})
            assert r.status_code == 200 and r.json()["session_id"] == "sess-x"  # session discovered from the server
            s = wait_for(c, "/agent/status", 200).json()
            assert s["mode"] == "replay"
            assert TOKEN not in r.text
    finally:
        server.should_exit = True
