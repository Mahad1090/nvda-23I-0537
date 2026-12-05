"""Local mock of the instructor market API (contract v1 + v2 agent-events). Development/testing only.

python -m src.mock_server --csv data/nvda.csv --events 20 --window 30 --gap 10 --port 9000 \
    [--shift-from 8 --shift-mult 3] [--malformed 4]
"""
import argparse
import copy
import json
import math
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse

PRED_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
             "direction", "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256",
             "drift_detected", "reason_code"}
EVIDENCE_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action",
                 "outcome", "model_version", "details"}
ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE", "REJECT",
           "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}
ABSTAIN_CODES = {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None


def shift_volatility(bars, start, mult):
    """Scale close-to-close log returns from index `start` on; keep OHLC consistent."""
    out = copy.deepcopy(bars)
    for i in range(max(start, 1), len(out)):
        r = math.log(bars[i]["close"] / bars[i - 1]["close"]) * mult
        f = out[i - 1]["close"] * math.exp(r) / bars[i]["close"]
        for k in ("open", "high", "low", "close"):  # same positive factor keeps OHLC order
            out[i][k] = round(bars[i][k] * f, 4)
    return out


class MockMarket:
    def __init__(self, bars, warmup, token="dev-token", roll_no="23I-0537", session_id="mock-01",
                 window_s=90, poll_seconds=1, evidence_grace_s=600):
        self.all, self.idx = bars, warmup
        self.token, self.roll_no, self.session_id = token, roll_no, session_id
        self.window_s, self.poll_seconds, self.evidence_grace_s = window_s, poll_seconds, evidence_grace_s
        self.phase, self.event_no, self.event_id, self.deadline, self.finished_at = "WAITING", 0, None, None, None
        self.predictions, self.evidence = {}, {}
        self.faults = []            # status codes forced on the next prediction POSTs, e.g. [503, 503]
        self.evidence_faults = []   # same for agent-events POSTs
        self.overrides = {}         # date -> replacement bar dict (malformed) in visible snapshots
        self.mismatch_once = False  # next GET /v1/bars reports a different event_id
        self.lock = threading.RLock()

    # ---- control ----
    def open_next(self):
        with self.lock:
            if self.idx >= len(self.all) - 1:
                return self.finish()
            self.idx += 1
            self.event_no += 1
            self.event_id = f"evt-{self.event_no:04d}"
            self.phase = "OPEN"
            self.deadline = datetime.now(timezone.utc) + timedelta(seconds=self.window_s)

    def close(self):
        with self.lock:
            self.phase = "CLOSED"

    def finish(self):
        with self.lock:
            if self.phase != "FINISHED":
                self.idx = min(self.idx + 1, len(self.all))  # final target-day bar becomes visible
                self.phase, self.event_id, self.deadline = "FINISHED", None, None
                self.finished_at = datetime.now(timezone.utc)

    # ---- views ----
    def as_of(self):
        return None if self.phase == "WAITING" else self.all[self.idx - 1]["date"]

    def next_session(self):
        return self.all[self.idx]["date"] if self.phase in ("OPEN", "CLOSED") and self.idx < len(self.all) else None

    def session(self):
        with self.lock:
            open_ = self.phase in ("OPEN", "CLOSED")
            ev_deadline = self.finished_at + timedelta(seconds=self.evidence_grace_s) if self.finished_at else None
            return {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase,
                    "as_of": self.as_of(), "next_session": self.next_session(),
                    "event_id": self.event_id if open_ else None, "deadline_utc": iso(self.deadline) if open_ else None,
                    "poll_seconds": self.poll_seconds, "evidence_deadline_utc": iso(ev_deadline)}

    def bars(self, limit):
        with self.lock:
            visible = [copy.deepcopy(self.overrides.get(b["date"], b)) for b in self.all[:self.idx]][-limit:]
            event_id = self.event_id if self.phase in ("OPEN", "CLOSED") else None
            if self.mismatch_once and event_id:
                self.mismatch_once, event_id = False, "evt-stale"
            return {"session_id": self.session_id, "event_id": event_id, "as_of": self.as_of(), "bars": visible}

    # ---- submissions ----
    def _identity(self, p):
        if p.get("roll_no") != self.roll_no:
            return 403, "IDENTITY_MISMATCH", "roll_no does not match credentials"
        if p.get("session_id") != self.session_id:
            return 409, "STALE_SESSION", "unknown session"
        return None

    def submit_prediction(self, p):
        with self.lock:
            if self.faults:
                code = self.faults.pop(0)
                return code, {"error_code": "INJECTED", "message": f"injected {code}"}, {"Retry-After": "0"}
            if not isinstance(p, dict) or set(p) != PRED_KEYS:
                return 422, {"error_code": "SCHEMA", "message": "keys do not match contract"}, {}
            bad = self._identity(p)
            if bad:
                return bad[0], {"error_code": bad[1], "message": bad[2]}, {}
            prev = self.predictions.get(p["event_id"])
            if prev:
                same = prev[0] == p
                return (200, prev[1], {}) if same else (409, {"error_code": "CONFLICT", "message": "conflict"}, {})
            if (p["event_id"] != self.event_id or self.phase != "OPEN"
                    or datetime.now(timezone.utc) > self.deadline):
                return 409, {"error_code": "CLOSED", "message": "event closed or stale"}, {}
            err = self._validate_prediction(p)
            if err:
                return 422, {"error_code": "INVALID", "message": err}, {}
            receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": iso(datetime.now(timezone.utc)),
                       "status": "ACCEPTED"}
            self.predictions[p["event_id"]] = (p, receipt)
            return 201, receipt, {}

    def _validate_prediction(self, p):
        if p["schema_version"] != "1.0" or p["symbol"] != "NVDA" or not isinstance(p["drift_detected"], bool):
            return "schema_version/symbol/drift_detected"
        if p["as_of"] != self.as_of() or p["target_date"] != self.next_session():
            return "as_of/target_date mismatch"
        if p["status"] == "PREDICTED":
            pr = p["probability_up"]
            if not isinstance(pr, (int, float)) or isinstance(pr, bool) or not 0 <= pr <= 1:
                return "probability_up"
            if p["direction"] != ("UP" if pr > 0.5 else "DOWN") or p["reason_code"] != "OK":
                return "direction/reason_code"
            if not p["model_sha256"] or not p["data_sha256"] or p["trained_through"] > p["as_of"]:
                return "provenance"
        elif p["status"] == "ABSTAINED":
            if p["direction"] is not None or p["probability_up"] is not None or p["reason_code"] not in ABSTAIN_CODES:
                return "abstention fields"
            if p["data_sha256"] is None and p["reason_code"] != "INVALID_DATA":
                return "data_sha256 null only for INVALID_DATA"
        else:
            return "status"
        return None

    def submit_evidence(self, p, size):
        with self.lock:
            if self.evidence_faults:
                code = self.evidence_faults.pop(0)
                return code, {"error_code": "INJECTED", "message": f"injected {code}"}
            if size > 64 * 1024:
                return 413, {"error_code": "TOO_LARGE", "message": "body over 64 KiB"}
            if not isinstance(p, dict) or set(p) != EVIDENCE_KEYS or p["schema_version"] != "1.0" \
                    or p["action"] not in ACTIONS or not isinstance(p["details"], dict) \
                    or not p["outcome"] or not 0 < len(p["evidence_id"] or "") <= 128:
                return 422, {"error_code": "SCHEMA", "message": "invalid evidence"}
            bad = self._identity(p)
            if bad:
                return bad[0], {"error_code": bad[1], "message": bad[2]}
            prev = self.evidence.get(p["evidence_id"])
            if prev:
                return (200, prev[1]) if prev[0] == p else (409, {"error_code": "CONFLICT", "message": "conflict"})
            receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": iso(datetime.now(timezone.utc)),
                       "status": "ACCEPTED"}
            self.evidence[p["evidence_id"]] = (p, receipt)
            return 201, receipt


def create_app(m: MockMarket):
    app = FastAPI(title="mock instructor API")

    def auth(req):
        return req.headers.get("authorization") == f"Bearer {m.token}"

    def unauthorized():
        return JSONResponse({"error_code": "UNAUTHORIZED", "message": "invalid credentials"}, 401)

    @app.get("/v1/session")
    def session(req: Request):
        return m.session() if auth(req) else unauthorized()

    @app.get("/v1/bars")
    def bars(req: Request, limit: int = Query(750, ge=1, le=1500)):
        return m.bars(limit) if auth(req) else unauthorized()

    @app.post("/v1/predictions")
    async def predictions(req: Request):
        if not auth(req):
            return unauthorized()
        try:
            body = await req.json()
        except ValueError:
            return JSONResponse({"error_code": "SCHEMA", "message": "invalid JSON"}, 422)
        code, out, headers = m.submit_prediction(body)
        return JSONResponse(out, code, headers=headers)

    @app.post("/v1/agent-events")
    async def agent_events(req: Request):
        if not auth(req):
            return unauthorized()
        raw = await req.body()
        try:
            body = json.loads(raw)
        except ValueError:
            return JSONResponse({"error_code": "SCHEMA", "message": "invalid JSON"}, 422)
        code, out = m.submit_evidence(body, len(raw))
        return JSONResponse(out, code)

    @app.post("/mock/advance")
    def advance(action: str = Query(..., pattern="^(open|close|finish)$")):
        {"open": m.open_next, "close": m.close, "finish": m.finish}[action]()
        return m.session()

    @app.get("/mock/state")
    def state():
        return {"session": m.session(), "predictions": {k: v[0] for k, v in m.predictions.items()},
                "evidence_count": len(m.evidence)}

    return app


def main():
    import uvicorn

    from src.data import load_csv
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/nvda.csv")
    ap.add_argument("--events", type=int, default=20)
    ap.add_argument("--window", type=float, default=30, help="seconds an event stays OPEN")
    ap.add_argument("--gap", type=float, default=10, help="seconds between events (CLOSED)")
    ap.add_argument("--warmup-delay", type=float, default=15)
    ap.add_argument("--shift-from", type=int, default=0, help="event number where volatility shift starts")
    ap.add_argument("--shift-mult", type=float, default=3.0)
    ap.add_argument("--malformed", type=int, default=0, help="event number whose as_of bar has a null close")
    ap.add_argument("--token", default="dev-token")
    ap.add_argument("--session", default="mock-01")
    ap.add_argument("--roll", default="23I-0537")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=9000)
    a = ap.parse_args()
    bars = load_csv(a.csv)
    warmup = len(bars) - a.events - 1
    if a.shift_from:
        bars = shift_volatility(bars, warmup + a.shift_from, a.shift_mult)
    m = MockMarket(bars, warmup, a.token, a.roll, a.session, window_s=a.window)

    def driver():
        time.sleep(a.warmup_delay)
        for n in range(1, a.events + 1):
            m.open_next()
            if n == a.malformed:
                m.overrides[m.as_of()] = {**m.all[m.idx - 1], "close": None}
            elif a.malformed and n == a.malformed + 1:
                m.overrides.clear()  # repaired in the next release
            time.sleep(a.window)
            m.close()
            time.sleep(a.gap)
        m.finish()
    threading.Thread(target=driver, daemon=True).start()
    uvicorn.run(create_app(m), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
