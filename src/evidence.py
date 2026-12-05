"""Durable local evidence: JSONL logs, raw snapshots, submission store, central-evidence outbox."""
import json
import math
import os
import re
import threading
import uuid
from pathlib import Path

from src.registry import now_utc, write_json_atomic

ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE",
           "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}
MAX_EVIDENCE_BYTES = 60_000  # server limit is 64 KiB


def clean(o):
    """JSON has no NaN/Infinity: non-finite numbers become null; numpy scalars become Python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def safe_name(s):
    """Server-provided ids become file names: keep them inside our directory."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(s))[:120] or "_"


class Evidence:
    def __init__(self, root, roll_no, session_id=None):
        self.root = Path(root)
        self.roll_no = roll_no
        self.ns = safe_name(session_id or "offline")  # event ids repeat across sessions: namespace by session
        self.lock = threading.Lock()
        for sub in ("snapshots", "submissions", "outbox"):
            (self.root / sub / self.ns).mkdir(parents=True, exist_ok=True)
        (self.root / "state").mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "state" / f"{self.ns}.json"

    def append(self, name, obj):
        line = json.dumps(clean(obj), ensure_ascii=False, allow_nan=False, default=str) + "\n"
        with self.lock, open(self.root / name, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def event(self, session_id, event_id, action, outcome, model_version, details):
        if action not in ACTIONS:
            raise ValueError(f"unknown agent action {action!r}")
        rec = {"timestamp_utc": now_utc(), "roll_no": self.roll_no, "session_id": session_id or None,
               "event_id": event_id, "action": action, "outcome": outcome, "model_version": model_version,
               "details": clean(details)}
        self.append("agent_events.jsonl", rec)
        return rec

    def archive_snapshot(self, name, content):
        """Write-once: the first received copy for an event is preserved even if later repaired."""
        p = self.root / "snapshots" / self.ns / f"{safe_name(name)}.json"
        if not p.exists():
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(content)
            os.replace(tmp, p)
        return str(p.relative_to(self.root))

    # ---- prediction submissions: payload persisted before sending, receipt attached on success ----
    def _sub_path(self, event_id):
        return self.root / "submissions" / self.ns / f"{safe_name(event_id)}.json"

    def load_submission(self, event_id):
        p = self._sub_path(event_id)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def save_submission(self, event_id, rec):
        write_json_atomic(self._sub_path(event_id), rec)

    # ---- central evidence outbox ----
    def enqueue(self, session_id, rec):
        """Persist an agent-events envelope for delivery; returns the evidence_id."""
        evidence_id = f"{rec['event_id'] or 'session'}-{rec['action'].lower()}-{uuid.uuid4().hex[:12]}"[:128]
        details = rec["details"]
        if len(json.dumps(details, default=str)) > MAX_EVIDENCE_BYTES:
            details = {"truncated": True, "reason": "details exceeded size limit",
                       "keys": sorted(details)[:50]}
        payload = {"schema_version": "1.0", "roll_no": self.roll_no, "session_id": session_id,
                   "event_id": rec["event_id"], "evidence_id": evidence_id, "timestamp_utc": rec["timestamp_utc"],
                   "action": rec["action"], "outcome": str(rec["outcome"]), "model_version": rec["model_version"],
                   "details": json.loads(json.dumps(details, default=str))}
        write_json_atomic(self.root / "outbox" / self.ns / f"{safe_name(evidence_id)}.json",
                          {"payload": payload, "receipt": None, "attempts": 0, "final_error": None})
        return evidence_id

    def pending_outbox(self):
        out = []
        for p in sorted((self.root / "outbox" / self.ns).glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec["receipt"] is None and rec["final_error"] is None:
                out.append((p, rec))
        return out
