"""The mock must enforce the contract, otherwise agent tests against it prove nothing."""
import pytest
from fastapi.testclient import TestClient

from src.data import validate_bars
from src.mock_server import MockMarket, create_app, shift_volatility
from tests.test_features import synthetic

H = {"Authorization": "Bearer dev-token"}


@pytest.fixture
def mock():
    bars = synthetic(120).to_dict("records")
    m = MockMarket(bars, warmup=100)
    return m, TestClient(create_app(m))


def payload(m, **kw):
    s = m.session()
    p = {"schema_version": "1.0", "roll_no": "23I-0537", "session_id": "mock-01", "event_id": s["event_id"],
         "symbol": "NVDA", "as_of": s["as_of"], "target_date": s["next_session"], "status": "PREDICTED",
         "direction": "UP", "probability_up": 0.6, "model_version": "v", "model_sha256": "a" * 64,
         "trained_through": s["as_of"], "data_sha256": "b" * 64, "drift_detected": False, "reason_code": "OK"}
    return {**p, **kw}


def test_auth_and_waiting(mock):
    m, c = mock
    assert c.get("/v1/session").status_code == 401
    s = c.get("/v1/session", headers=H).json()
    assert s["phase"] == "WAITING" and s["event_id"] is None and s["as_of"] is None
    b = c.get("/v1/bars?limit=50", headers=H).json()
    assert b["event_id"] is None and len(b["bars"]) == 50


def test_prediction_idempotency_and_conflict(mock):
    m, c = mock
    m.open_next()
    p = payload(m)
    r1 = c.post("/v1/predictions", json=p, headers=H)
    r2 = c.post("/v1/predictions", json=p, headers=H)
    assert r1.status_code == 201 and r2.status_code == 200 and r1.json() == r2.json()
    assert c.post("/v1/predictions", json=payload(m, probability_up=0.4, direction="DOWN"),
                  headers=H).status_code == 409
    m.close()
    assert c.post("/v1/predictions", json=p, headers=H).status_code == 200  # receipt recovery after close


@pytest.mark.parametrize("change,code", [({"direction": "DOWN"}, 422), ({"roll_no": "X"}, 403),
                                         ({"probability_up": 1.5}, 422), ({"target_date": "2099-01-01"}, 422)])
def test_prediction_validation(mock, change, code):
    m, c = mock
    m.open_next()
    assert c.post("/v1/predictions", json=payload(m, **change), headers=H).status_code == code


def test_closed_event_rejects_new_submission(mock):
    m, c = mock
    m.open_next()
    m.close()
    assert c.post("/v1/predictions", json=payload(m), headers=H).status_code == 409


def test_evidence_contract(mock):
    m, c = mock
    e = {"schema_version": "1.0", "roll_no": "23I-0537", "session_id": "mock-01", "event_id": None,
         "evidence_id": "e1", "timestamp_utc": "2026-12-05T10:00:00Z", "action": "DRIFT_CHECK",
         "outcome": "OK", "model_version": None, "details": {}}
    assert c.post("/v1/agent-events", json=e, headers=H).status_code == 201
    assert c.post("/v1/agent-events", json=e, headers=H).status_code == 200
    assert c.post("/v1/agent-events", json={**e, "outcome": "X"}, headers=H).status_code == 409
    assert c.post("/v1/agent-events", json={**e, "evidence_id": "e2", "details": {"x": "y" * 70000}},
                  headers=H).status_code == 413


def test_finish_reveals_final_bar(mock):
    m, c = mock
    m.open_next()
    n = len(c.get("/v1/bars?limit=1500", headers=H).json()["bars"])
    m.finish()
    s = c.get("/v1/session", headers=H).json()
    assert s["phase"] == "FINISHED" and s["event_id"] is None and s["next_session"] is None
    assert s["evidence_deadline_utc"] and len(c.get("/v1/bars?limit=1500", headers=H).json()["bars"]) == n + 1


def test_shift_volatility_keeps_bars_valid():
    bars = synthetic(120).to_dict("records")
    _, issues = validate_bars(shift_volatility(bars, 100, 3.0))
    assert issues == []
