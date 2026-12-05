"""Agent against the mock instructor API over real HTTP."""
import json
import socket
import threading
import time

import pytest
import requests
import uvicorn

from src import metrics, registry
from src.agent import Agent
from src.config import load_config
from src.data import canonical_sha256
from src.mock_server import MockMarket, create_app, shift_volatility
from tests.test_features import synthetic

TOKEN = "test-token-SECRET"
PRED_KEYS = {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload", "http_status",
             "receipt", "error"}


def native_bars(n=820):
    return json.loads(synthetic(n).to_json(orient="records"))


def serve(m):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    server = uvicorn.Server(uvicorn.Config(create_app(m), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return server, f"http://127.0.0.1:{port}"


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    servers = []

    def make(bars=None, warmup=790, token=TOKEN, bars_limit=750, model_dir=None, window_s=60, **mock_kw):
        bars = bars or native_bars()
        session = mock_kw.pop("session", "mock-01")
        m = MockMarket(bars, warmup=warmup, token=TOKEN, roll_no="23I-0537", session_id=session,
                       window_s=window_s, **mock_kw)
        server, url = serve(m)
        servers.append(server)
        cfg = load_config({"ROLL_NO": "23I-0537", "DATA_MODE": "replay", "MARKET_API_URL": url,
                           "MARKET_API_TOKEN": token, "SESSION_ID": session, "BARS_LIMIT": str(bars_limit),
                           "EVIDENCE_PATH": str(tmp_path / "evidence"),
                           "MODEL_DIR": str(model_dir or tmp_path / "models")})
        new_agent = lambda: Agent(cfg, sync=True, sleep=lambda s: None)  # noqa: E731
        return m, new_agent(), new_agent, tmp_path / "evidence"
    yield make
    for s in servers:
        s.should_exit = True


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def actions(ev):
    return [(e["event_id"], e["action"], e["outcome"]) for e in jsonl(ev / "agent_events.jsonl")]


def test_full_replay(world):
    m, a, _, ev = world()
    a.tick()  # WAITING: warm-up
    assert a.status["state"] == "WAITING" and (ev / "snapshots" / "mock-01" / "warmup.json").exists()
    for _ in range(5):
        m.open_next()
        a.tick()
        a.tick()  # repeated poll of the same event: no new decision
        m.close()
        a.tick()
    m.finish()
    a.tick()

    assert len(m.predictions) == 5
    lines = jsonl(ev / "predictions.jsonl")
    assert len(lines) == 5 and all(set(x) == PRED_KEYS for x in lines)
    for x in lines:
        p = x["payload"]
        served = json.loads((ev / "snapshots" / "mock-01" / f"{p['event_id']}.json").read_bytes())["bars"]
        assert p["data_sha256"] == canonical_sha256(served)
        assert p == m.predictions[p["event_id"]][0] and x["http_status"] == 201
        assert p["status"] == "PREDICTED" and p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
        assert p["trained_through"] <= p["as_of"] < p["target_date"]
    drift_checks = {e["event_id"] for e, _ in m.evidence.values() if e["action"] == "DRIFT_CHECK"}
    assert drift_checks == {f"evt-{i:04d}" for i in range(1, 6)}
    assert len(jsonl(ev / "agent_receipts.jsonl")) == len(m.evidence)
    perf = json.loads((ev / "performance.json").read_text())
    assert perf["events"] == 5 and perf["coverage"] == 1.0 and perf["matured"] == 5
    st = a.agent_status()
    assert st["state"] == "FINISHED" and st["last_receipt_id"] and st["model_version"]
    for f in ev.rglob("*"):
        if f.is_file():
            assert TOKEN.encode() not in f.read_bytes(), f


def test_restart_resends_identical_payload(world, monkeypatch):
    m, a, new_agent, ev = world()
    a.tick()
    m.open_next()
    monkeypatch.setattr(a.client, "post_prediction", lambda p: (_ for _ in ()).throw(RuntimeError("crash")))
    with pytest.raises(RuntimeError):
        a.tick()  # decided + persisted, then crashed before sending
    pending = json.loads((ev / "submissions" / "mock-01" / "evt-0001.json").read_text())["payload"]
    b = new_agent()
    b.tick()
    assert m.predictions["evt-0001"][0] == pending and len(m.predictions) == 1


def test_restart_recovers_lost_receipt_with_identical_retry(world):
    m, a, new_agent, ev = world()
    a.tick()
    m.open_next()
    a.tick()
    original = m.predictions["evt-0001"][1]
    sub_path = ev / "submissions" / "mock-01" / "evt-0001.json"
    sub = json.loads(sub_path.read_text())
    sub["receipt"] = None  # server accepted, response lost before we stored it
    sub_path.write_text(json.dumps(sub))
    b = new_agent()
    b.tick()
    assert json.loads(sub_path.read_text())["receipt"] == original
    assert jsonl(ev / "predictions.jsonl")[-1]["http_status"] == 200


def test_malformed_as_of_abstains_and_original_snapshot_kept(world):
    m, a, _, ev = world()
    a.tick()
    before = metrics.VALIDATION_FAILURES._value.get()
    m.open_next()
    m.overrides[m.as_of()] = {**m.all[m.idx - 1], "close": None}
    a.tick()
    p = m.predictions["evt-0001"][0]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA" and p["probability_up"] is None
    assert metrics.VALIDATION_FAILURES._value.get() == before + 1
    m.close()
    a.tick()
    m.overrides.clear()  # repaired in the next release
    m.open_next()
    a.tick()
    assert m.predictions["evt-0002"][0]["status"] == "PREDICTED"
    assert b'"close":null' in (ev / "snapshots" / "mock-01" / "evt-0001.json").read_bytes().replace(b" ", b"")
    assert ("evt-0001", "VALIDATE", "FAILED") in actions(ev)


def test_transient_errors_retried_then_accepted(world):
    m, a, _, ev = world()
    a.tick()
    before = metrics.SUBMISSION_FAILURES._value.get()
    m.faults = [503, 429]
    m.open_next()
    a.tick()
    assert "evt-0001" in m.predictions
    assert [x["http_status"] for x in jsonl(ev / "predictions.jsonl")] == [503, 429, 201]
    assert metrics.SUBMISSION_FAILURES._value.get() == before + 2


@pytest.mark.parametrize("code", [409, 422])
def test_non_transient_errors_not_retried(world, code):
    m, a, _, ev = world()
    a.tick()
    m.faults = [code]
    m.open_next()
    a.tick()
    a.tick()
    assert [x["http_status"] for x in jsonl(ev / "predictions.jsonl")] == [code]
    assert "evt-0001" not in m.predictions


def test_bad_token_is_config_error(world):
    m, a, _, ev = world(token="wrong")
    a.tick()
    assert a.status["state"] == "CONFIG_ERROR" and not a.ready()


def test_event_mismatch_discarded_then_processed(world):
    m, a, _, ev = world()
    a.tick()
    m.open_next()
    m.mismatch_once = True
    assert a.tick() == 0.5 and not m.predictions
    a.tick()
    assert "evt-0001" in m.predictions and ("evt-0001", "FETCH", "EVENT_MISMATCH") in actions(ev)


def test_insufficient_data_and_missing_model_abstain(world, tmp_path):
    m, a, _, ev = world(bars_limit=30)
    a.tick()
    m.open_next()
    a.tick()
    assert m.predictions["evt-0001"][0]["reason_code"] == "INSUFFICIENT_DATA"

    empty = tmp_path / "empty_models"
    empty.mkdir()
    (empty / "registry.json").write_text('{"serving": null, "versions": {}, "history": []}')
    m2, a2, _, _ = world(model_dir=empty, session="mock-02")  # same volume, new session, same event ids
    a2.tick()
    m2.open_next()
    a2.tick()
    p = m2.predictions["evt-0001"][0]
    assert p["reason_code"] == "MODEL_UNAVAILABLE" and p["model_version"] is None and not a2.ready()


def test_drift_triggers_one_gated_retrain(world):
    warmup = 790
    bars = shift_volatility(native_bars(), warmup - 15, 4.0)
    m, a, _, ev = world(bars=bars, warmup=warmup)
    a.tick()
    for _ in range(4):
        m.open_next()
        a.tick()
        m.close()
        a.tick()
    acts = actions(ev)
    names = [x[1] for x in acts]
    assert ("evt-0001", "DRIFT_CHECK", "DETECTED") in acts
    assert names.count("RETRAIN_REQUESTED") == 1  # one per drift episode
    i = names.index("RETRAIN_REQUESTED")
    tail = names[i:]
    assert tail.index("TRAIN") < tail.index("QUALITY_CHECK")
    assert "PROMOTE" in tail or "REJECT" in tail
    sent = {e["action"] for e, _ in m.evidence.values()}
    assert {"DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK"} <= sent
    assert all(p["drift_detected"] for p, _ in m.predictions.values())


def test_blocked_retrain_stays_pending(world, monkeypatch):
    from src import drift
    real = drift.check
    monkeypatch.setattr(drift, "check", lambda df, o: {**real(df, o), "detected": True})
    m, a, _, ev = world(bars_limit=200)  # < 300 labeled rows visible
    a.tick()
    before = metrics.RETRAIN_BLOCKED._value.get()
    for _ in range(2):
        m.open_next()
        a.tick()
    assert metrics.RETRAIN_BLOCKED._value.get() == before + 2  # retried automatically on the next event
    assert a.st["pending_retrain"] is not None
    # both attempts are attributed to the triggering drift event (linked by trigger_evidence_id)
    assert [x for x in actions(ev) if x[1] == "TRAIN"] == [("evt-0001", "TRAIN", "BLOCKED")] * 2


def test_offline_makes_no_http_calls(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("offline mode made an HTTP call")
    monkeypatch.setattr(requests.Session, "request", boom)
    cfg = load_config({"ROLL_NO": "23I-0537", "EVIDENCE_PATH": str(tmp_path / "ev"),
                       "MODEL_DIR": str(tmp_path / "models"), "DATASET_PATH": "data/nvda.csv"})
    a = Agent(cfg)
    a.run()
    assert a.client is None and a.status["state"] == "OFFLINE_READY"
    assert a.latest["status"] == "PREDICTED" and a.latest["event_id"] is None
    assert not (tmp_path / "ev" / "state" / "offline.json").exists()


def test_evidence_transient_failure_is_retried_until_delivered(world):
    m, a, _, ev = world()
    a.tick()
    m.evidence_faults = [503]
    m.open_next()
    a.tick()  # sync mode flushes once after the event: first envelope hits the 503 and stays pending
    assert a.ev.pending_outbox(), "failed envelope must stay pending"
    a.flush_evidence()
    assert not a.ev.pending_outbox()
    receipts = jsonl(ev / "agent_receipts.jsonl")
    assert [r["http_status"] for r in receipts].count(503) == 1
    assert len({r["payload"]["evidence_id"] for r in receipts}) == len(m.evidence)  # every envelope delivered
    assert all(set(r) == {"timestamp_utc", "payload", "http_status", "receipt", "error"} for r in receipts)


def test_evidence_contract_error_is_not_retried(world):
    m, a, _, ev = world()
    a.tick()
    m.evidence_faults = [422]
    m.open_next()
    a.tick()
    a.flush_evidence()
    a.flush_evidence()
    receipts = jsonl(ev / "agent_receipts.jsonl")
    rejected = [r["payload"]["evidence_id"] for r in receipts if r["http_status"] == 422]
    assert len(rejected) == 1 and rejected[0] not in m.evidence
    assert sum(r["payload"]["evidence_id"] == rejected[0] for r in receipts) == 1  # sent exactly once


def test_closed_phase_identical_retry_recovers_receipt(world):
    m, a, new_agent, ev = world()
    a.tick()
    m.open_next()
    a.tick()
    original = m.predictions["evt-0001"][1]
    sub_path = ev / "submissions" / "mock-01" / "evt-0001.json"
    sub = json.loads(sub_path.read_text())
    sub["receipt"] = None  # accepted by the server, response lost
    sub_path.write_text(json.dumps(sub))
    m.close()
    b = new_agent()
    b.tick()  # CLOSED: no new decision, one identical retry
    assert json.loads(sub_path.read_text())["receipt"] == original
    b.tick()
    assert [x["http_status"] for x in jsonl(ev / "predictions.jsonl")] == [201, 200]  # retried once only


def test_retrain_crash_keeps_incumbent_and_gives_up_after_limit(world, monkeypatch):
    from src import drift, train
    real = drift.check
    monkeypatch.setattr(drift, "check", lambda df, o: {**real(df, o), "detected": True})
    monkeypatch.setattr(train, "train", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk full")))
    m, a, _, ev = world()
    a.tick()
    serving = a.model_version
    before = metrics.RETRAINS.labels("failed")._value.get()
    for _ in range(4):
        m.open_next()
        a.tick()
    assert metrics.RETRAINS.labels("failed")._value.get() == before + 3  # MAX_RETRAIN_FAILURES
    assert a.st["pending_retrain"] is None and a.model_version == serving
    assert len(m.predictions) == 4  # predictions continued throughout


def test_retrain_rejection_recorded_and_incumbent_kept(world, monkeypatch):
    from src import drift, train
    real_check, real_gate = drift.check, train.quality_gate
    monkeypatch.setattr(drift, "check", lambda df, o: {**real_check(df, o), "detected": True})
    monkeypatch.setattr(train, "quality_gate", lambda *a, **k: {**real_gate(*a, **k), "passed": False})
    m, a, _, ev = world()
    a.tick()
    serving = a.model_version
    m.open_next()
    a.tick()
    names = [x[1] for x in actions(ev)]
    assert "REJECT" in names and "PROMOTE" not in names and a.model_version == serving
    reject = next(e for e, _ in m.evidence.values() if e["action"] == "REJECT")
    assert reject["details"]["serving_version"] == serving and "failed_checks" in reject["details"]


def test_transient_failures_stop_before_deadline_and_stay_pending(world):
    m, a, _, ev = world(window_s=1)  # deadline 1 s away: retrying would cross the 2 s safety margin
    a.tick()
    m.faults = [503]
    m.open_next()
    a.tick()
    sub = json.loads((ev / "submissions" / "mock-01" / "evt-0001.json").read_text())
    assert sub["attempts"] == 1 and sub["receipt"] is None and sub["final_error"] is None
    assert ("evt-0001", "ERROR", "SUBMIT_DEADLINE") in actions(ev)


def test_session_mismatch_never_submits(world):
    m, a, _, ev = world()
    m.session_id = "someone-elses-session"
    m.open_next()
    a.tick()
    a.tick()
    assert a.status["state"] == "SESSION_MISMATCH" and not m.predictions
    assert [x for x in actions(ev) if x[2] == "SESSION_MISMATCH"] == [(None, "ERROR", "SESSION_MISMATCH")]


def test_unattended_run_loop(world):
    m, a, _, ev = world()
    a.sync = False  # real mode: background evidence thread, no manual flushes
    t = threading.Thread(target=a.run, daemon=True)
    t.start()
    try:
        for _ in range(2):
            m.open_next()
            deadline = time.time() + 15
            while m.event_id not in m.predictions and time.time() < deadline:
                time.sleep(0.1)
            m.close()
        m.finish()
        t.join(timeout=15)
        assert not t.is_alive(), "prediction polling must stop after FINISHED"
        deadline = time.time() + 15
        while a.ev.pending_outbox() and time.time() < deadline:  # evidence keeps flowing after FINISHED
            time.sleep(0.2)
        assert set(m.predictions) == {"evt-0001", "evt-0002"} and not a.ev.pending_outbox()
    finally:
        a.stop.set()


def test_model_promoted_by_another_process_is_reloaded(world):
    m, a, _, _ = world()
    a.tick()
    before = a.model_version
    other = next(v for v, meta in registry.load(a.model_dir)["versions"].items()
                 if meta["status"] == "promoted" and v != before)
    registry.promote(other, "manual make train", a.model_dir)  # e.g. `docker compose exec app make train`
    a.tick()
    assert a.model_version == other != before
