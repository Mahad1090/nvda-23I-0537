import json

from src.evidence import Evidence, safe_name


def test_safe_name_blocks_path_traversal():
    assert "/" not in safe_name("../../etc/passwd") and safe_name("evt-0007") == "evt-0007"


def test_snapshot_is_write_once(tmp_path):
    ev = Evidence(tmp_path, "23I-0537")
    ev.archive_snapshot("evt-1", b'{"bars":[1]}')
    ev.archive_snapshot("evt-1", b'{"bars":[2]}')  # later repaired snapshot
    assert (tmp_path / "snapshots" / "offline" / "evt-1.json").read_bytes() == b'{"bars":[1]}'


def test_event_and_outbox_envelope(tmp_path):
    ev = Evidence(tmp_path, "23I-0537")
    rec = ev.event("s1", "evt-1", "DRIFT_CHECK", "OK", "nvda-v3", {"statistic": 1.1, "threshold": 2.0})
    eid = ev.enqueue("s1", rec)
    line = json.loads((tmp_path / "agent_events.jsonl").read_text())
    assert set(line) == {"timestamp_utc", "roll_no", "session_id", "event_id", "action", "outcome",
                         "model_version", "details"}
    (_, pending), = ev.pending_outbox()
    p = pending["payload"]
    assert p["evidence_id"] == eid and len(eid) <= 128 and p["schema_version"] == "1.0"
    assert set(p) == {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc",
                      "action", "outcome", "model_version", "details"}


def test_oversized_details_truncated(tmp_path):
    ev = Evidence(tmp_path, "r")
    rec = ev.event("s", "e", "TRAIN", "ok", None, {"blob": "x" * 70_000})
    ev.enqueue("s", rec)
    (_, pending), = ev.pending_outbox()
    assert pending["payload"]["details"]["truncated"] is True
    assert len(json.dumps(pending["payload"])) < 64 * 1024


def test_non_finite_numbers_become_null(tmp_path):
    import numpy as np
    ev = Evidence(tmp_path, "r")
    rec = ev.event("s", "e", "DRIFT_CHECK", "OK", None, {"a": float("inf"), "b": np.float64("nan"), "c": np.int64(3)})
    assert rec["details"] == {"a": None, "b": None, "c": 3}
    assert json.loads((tmp_path / "agent_events.jsonl").read_text())["details"] == {"a": None, "b": None, "c": 3}
