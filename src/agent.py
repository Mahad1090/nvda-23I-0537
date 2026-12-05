"""Operational agent: observe the session, decide among tools (fetch, validate, drift, predict/abstain,
submit, retrain), act, and persist a trace of every decision.

States (GET /agent/status): STARTING, OFFLINE_READY, WAITING, PROCESSING, SUBMITTED, CLOSED, FINISHED,
CONFIG_ERROR (bad credentials/identity), SESSION_MISMATCH, ERROR (unexpected, retried next poll).
"""
import json
import logging
import math
import shutil
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import drift, metrics, registry
from src.client import MarketClient
from src.data import REQUIRED, canonical_sha256, load_csv, validate_bars
from src.evidence import Evidence, clean
from src.features import FEATURES, baseline_prob, build_features

log = logging.getLogger("agent")
REPO = Path(__file__).resolve().parents[1]
SUBMIT_MARGIN_S = 2.0      # stop retrying this long before the server deadline
MAX_RETRAIN_FAILURES = 3   # crashed training attempts per drift episode before giving up
EVIDENCE_GRACE = timedelta(minutes=10)  # spec: evidence cutoff is at least 10 min after FINISHED


def parse_ts(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) if s else None


def seed_models(model_dir):
    """An empty model volume gets the models shipped in the image."""
    src = REPO / "models"
    if not (model_dir / "registry.json").exists() and (src / "registry.json").exists() \
            and model_dir.resolve() != src.resolve():
        shutil.copytree(src, model_dir, dirs_exist_ok=True)


class Agent:
    def __init__(self, cfg, client=None, sync=False, sleep=time.sleep):
        self.cfg, self.sync, self.sleep = cfg, sync, sleep
        self.ev = Evidence(cfg.evidence_path, cfg.roll_no, cfg.session_id if cfg.replay else None)
        self.model_dir = Path(cfg.model_dir)
        seed_models(self.model_dir)
        self.client = client or (MarketClient(cfg.market_api_url, cfg.market_api_token) if cfg.replay else None)
        self.lock = threading.RLock()
        self.train_lock = threading.Lock()
        self.stop = threading.Event()
        self.state_path = self.ev.state_path
        self.st = self._load_state()
        self.status = {"state": "STARTING", "last_action": None, "phase": None,
                       "last_event_id": self.st["last_event_id"], "drift_detected": self.st["drift_detected"],
                       "last_receipt_id": self.st["last_receipt_id"], "retraining": False}
        self.latest = self.st["latest_payload"]
        self.serving = None
        self.reload_model()

    # ---------- state ----------
    def _load_state(self):
        default = {"history": {}, "seen_issues": [], "open_predictions": [], "outcomes": [], "events": {},
                   "drift_active": False, "drift_detected": False, "pending_retrain": None,
                   "last_event_id": None, "last_receipt_id": None, "latest_payload": None, "warmup_done": False,
                   "finished": False, "evidence_deadline": None, "identity_error": None}
        if self.state_path.exists():
            default.update(json.loads(self.state_path.read_text(encoding="utf-8")))
        return default

    def save(self):
        if self.cfg.replay:  # offline runs never persist into the replay state
            with self.lock:
                registry.write_json_atomic(self.state_path, self.st)

    def reload_model(self):
        self._pointer = registry.load(self.model_dir)["serving"]
        res = registry.load_serving(self.model_dir)
        with self.lock:
            self.serving = res
        metrics.set_model(res and res[1]["version"])
        metrics.READY.set(1 if res else 0)
        return res

    @property
    def model_version(self):
        s = self.serving
        return s[1]["version"] if s else None

    def ready(self):
        return self.serving is not None and self.status["state"] not in ("CONFIG_ERROR",)

    def agent_status(self):
        return {"roll_no": self.cfg.roll_no, "last_event_id": self.status["last_event_id"],
                "state": self.status["state"], "last_action": self.status["last_action"],
                "model_version": self.model_version, "drift_detected": self.status["drift_detected"],
                "last_receipt_id": self.status["last_receipt_id"], "mode": self.cfg.data_mode,
                "phase": self.status["phase"], "retraining": self.status["retraining"],
                "pending_retrain": self.st["pending_retrain"] is not None,
                "evidence_pending": len(self.ev.pending_outbox()) if self.cfg.replay else 0}

    def record(self, event_id, action, outcome, details, central=True):
        """Local trace always; central evidence in replay. Returns the evidence id (or None)."""
        rec = self.ev.event(self.cfg.session_id or None, event_id, action, outcome, self.model_version, details)
        self.status["last_action"] = action
        if central and self.cfg.replay:
            eid = self.ev.enqueue(self.cfg.session_id, rec)
            metrics.EVIDENCE_PENDING.inc()
            return eid
        return None

    # ---------- decision (shared by offline and replay) ----------
    def decide(self, s, bars, history):
        """Validate, merge, drift-check, predict or abstain. Returns (payload, ctx)."""
        as_of = s["as_of"]
        data_sha = canonical_sha256(bars) if isinstance(bars, list) else None
        rows = bars if isinstance(bars, list) else []
        valid_df, issues = validate_bars(rows)
        valid_dates = set(valid_df["date"])
        for b in rows:  # snapshot is authoritative for its covered dates when the bar is valid
            if isinstance(b, dict) and b.get("date") in valid_dates:
                history[b["date"]] = {k: b[k] for k in REQUIRED}
        seen = set(self.st["seen_issues"])
        new_issues = [i for i in issues if f"{i['date']}|{i['reason']}" not in seen]
        self.st["seen_issues"] += [f"{i['date']}|{i['reason']}" for i in new_issues]
        metrics.VALIDATION_FAILURES.inc(len(new_issues))

        hist = pd.DataFrame(sorted(history.values(), key=lambda b: b["date"]), columns=REQUIRED)
        hist = hist[hist["date"] <= as_of].reset_index(drop=True) if as_of else hist
        dr = drift.check(hist, self.st["outcomes"])
        for n in ("vol_ratio", "mean_z", "volume_shift"):
            metrics.DRIFT_STAT.labels(n).set(dr["data"].get(n, float("nan")))
        metrics.DRIFT.set(int(dr["detected"]))

        serving = self.serving
        model, meta = serving if serving else (None, None)
        p, base, reason = None, None, None
        if data_sha is None or as_of not in valid_dates:
            reason = "INVALID_DATA"
        else:
            feats = build_features(hist)
            row = feats[hist["date"] == as_of]
            base = float(baseline_prob(hist)[hist["date"] == as_of].iloc[0])
            if model is not None and meta["trained_through"] > as_of:
                # serving model saw data after as_of: use the newest earlier model that did not
                model, meta = registry.load_eligible(as_of, self.model_dir) or (None, None)
            if row.empty or row[FEATURES].isna().any(axis=None):
                reason = "INSUFFICIENT_DATA"
            elif model is None:
                reason = "MODEL_UNAVAILABLE"
            else:
                p = float(model.predict_proba(row[FEATURES])[0, 1])
                if not (math.isfinite(p) and 0 <= p <= 1):
                    p, reason = None, "MODEL_UNAVAILABLE"
        p = None if p is None else round(p, 6)
        payload = {"schema_version": "1.0", "roll_no": self.cfg.roll_no, "session_id": s.get("session_id"),
                   "event_id": s.get("event_id"), "symbol": "NVDA", "as_of": as_of,
                   "target_date": s.get("next_session"),
                   "status": "PREDICTED" if p is not None else "ABSTAINED",
                   "direction": None if p is None else ("UP" if p > 0.5 else "DOWN"),
                   "probability_up": p, "model_version": meta and meta["version"],
                   "model_sha256": meta and meta["sha256"], "trained_through": meta and meta["trained_through"],
                   "data_sha256": data_sha, "drift_detected": bool(dr["detected"]), "reason_code": reason or "OK"}
        ctx = clean({"issues": issues[:50], "n_issues": len(issues), "new_issues": len(new_issues),
                     "valid_rows": len(valid_df), "rows": len(rows), "drift": dr, "baseline": base})
        return payload, ctx

    # ---------- offline ----------
    def run_offline(self):
        bars = load_csv(self.cfg.dataset_path)
        df, _ = validate_bars(bars)
        s = {"session_id": None, "event_id": None, "as_of": df["date"].iloc[-1] if len(df) else None,
             "next_session": None}
        payload, ctx = self.decide(s, bars, {})
        self.latest = payload
        self.record(None, "VALIDATE", "PASSED" if not ctx["n_issues"] else "FAILED",
                    {"rows": ctx["rows"], "invalid": ctx["n_issues"], "issues": ctx["issues"][:10],
                     "dataset": self.cfg.dataset_path})
        self.record(None, "DRIFT_CHECK", "DETECTED" if ctx["drift"]["detected"] else "OK", ctx["drift"])
        self._record_decision(None, payload)
        self.status.update(state="OFFLINE_READY", drift_detected=payload["drift_detected"])
        return payload

    def _record_decision(self, event_id, payload):
        if payload["status"] == "PREDICTED":
            self.record(event_id, "PREDICT", payload["direction"],
                        {"probability_up": payload["probability_up"], "as_of": payload["as_of"],
                         "target_date": payload["target_date"], "model_sha256": payload["model_sha256"],
                         "data_sha256": payload["data_sha256"]})
        else:
            self.record(event_id, "ABSTAIN", payload["reason_code"],
                        {"reason_code": payload["reason_code"], "as_of": payload["as_of"],
                         "data_sha256": payload["data_sha256"]})

    # ---------- replay ----------
    def tick(self):
        """One poll iteration. Returns seconds to wait before the next one."""
        if registry.load(self.model_dir)["serving"] != self._pointer:  # promoted outside this process (make train)
            log.info("serving pointer changed, reloading model")
            self.reload_model()
        r = self.client.session_info()
        if r.status in (401, 403):
            self._config_error("session", r)
            return max(30.0, self.cfg.poll_seconds)
        if r.status != 200 or not isinstance(r.body, dict):
            self.status["state"] = "ERROR"
            return r.retry_after(self.cfg.poll_seconds)
        s = r.body
        poll = float(s.get("poll_seconds") or self.cfg.poll_seconds)
        if s.get("session_id") != self.cfg.session_id:
            if self.st["identity_error"] != s.get("session_id"):
                self.st["identity_error"] = s.get("session_id")
                self.record(None, "ERROR", "SESSION_MISMATCH",
                            {"expected": self.cfg.session_id, "received": s.get("session_id")}, central=False)
                self.save()
            self.status["state"] = "SESSION_MISMATCH"
            return poll
        phase = s.get("phase")
        self.status["phase"] = phase
        if phase == "WAITING":
            self._warmup()
        elif phase == "OPEN" and s.get("event_id"):
            return self._on_open(s, poll)
        elif phase == "CLOSED":
            self._on_closed(s)
        elif phase == "FINISHED":
            self._on_finished(s)
        return poll

    def _config_error(self, where, r):
        if self.status["state"] != "CONFIG_ERROR":
            self.record(None, "ERROR", "CONFIG_ERROR", {"where": where, "http_status": r.status, "error": r.error},
                        central=False)
        self.status["state"] = "CONFIG_ERROR"

    def _warmup(self):
        self.status["state"] = "WAITING"
        if self.st["warmup_done"]:
            return
        r = self.client.bars(self.cfg.bars_limit)
        if r.status != 200 or not isinstance(r.body, dict) or not isinstance(r.body.get("bars"), list):
            return
        snap = self.ev.archive_snapshot("warmup", r.content)
        _, issues = validate_bars(r.body["bars"])
        with self.lock:
            valid = {b["date"] for b in r.body["bars"] if isinstance(b, dict)} - {i["date"] for i in issues}
            for b in r.body["bars"]:
                if isinstance(b, dict) and b.get("date") in valid:
                    self.st["history"][b["date"]] = {k: b[k] for k in REQUIRED}
            self.st["warmup_done"] = True
            self.save()
        self.record(None, "FETCH", "WARMUP", {"rows": len(r.body["bars"]), "invalid": len(issues),
                                              "snapshot": snap}, central=False)

    def _on_open(self, s, poll):
        eid = s["event_id"]
        self.status["last_event_id"] = eid
        sub = self.ev.load_submission(eid)
        if sub and (sub.get("receipt") or sub.get("final_error")):
            self.status["state"] = "SUBMITTED"
            self._post_event(eid, sub)  # no-op if already done (recovers after a crash)
            return poll
        t0 = time.monotonic()
        if sub is None:
            self.status["state"] = "PROCESSING"
            r = self.client.bars(self.cfg.bars_limit)
            if r.status in (401, 403):
                self._config_error("bars", r)
                return poll
            body = r.body if isinstance(r.body, dict) else {}
            if r.status != 200 or not isinstance(body.get("bars"), list):
                self.record(eid, "FETCH", "FAILED", {"http_status": r.status, "error": r.error}, central=False)
                return min(poll, 1.0)
            if (body.get("session_id"), body.get("event_id"), body.get("as_of")) != (s["session_id"], eid,
                                                                                        s["as_of"]):
                self.record(eid, "FETCH", "EVENT_MISMATCH",
                            {"session": [s["session_id"], eid, s["as_of"]],
                             "bars": [body.get("session_id"), body.get("event_id"), body.get("as_of")]},
                            central=False)
                return 0.5  # discard and re-poll
            snap = self.ev.archive_snapshot(eid, r.content)
            with self.lock:
                payload, ctx = self.decide(s, body["bars"], self.st["history"])
            ctx["snapshot"] = snap
            sub = {"payload": payload, "receipt": None, "attempts": 0, "final_error": None,
                   "decided_at": registry.now_utc(), "deadline_utc": s.get("deadline_utc"), "ctx": ctx,
                   "post_done": False}
            self.ev.save_submission(eid, sub)  # persisted before sending: a restart resends this exact payload
            with self.lock:
                self.latest = payload
                self.st["latest_payload"], self.st["last_event_id"] = payload, eid
                self.st["events"][eid] = {"status": payload["status"], "accepted": False}
                self.st["drift_detected"] = self.status["drift_detected"] = payload["drift_detected"]
                self.save()
        self._submit(eid, sub, parse_ts(s.get("deadline_utc")))
        metrics.LATENCY.observe(time.monotonic() - t0)
        self._post_event(eid, sub)
        return poll

    def _on_closed(self, s):
        self.status["state"] = "CLOSED"
        eid = s.get("event_id")
        sub = eid and self.ev.load_submission(eid)
        if sub and not sub.get("receipt") and not sub.get("final_error") and not sub.get("closed_retry"):
            sub["closed_retry"] = True  # one identical retry may recover a receipt lost in transit
            self._submit(eid, sub, None)
            self._post_event(eid, sub)

    def _submit(self, eid, sub, deadline):
        payload = sub["payload"]
        while True:
            sub["attempts"] += 1
            self.ev.save_submission(eid, sub)
            r = self.client.post_prediction(payload)
            ok = r.status in (200, 201) and isinstance(r.body, dict) and r.body.get("receipt_id")
            self.ev.append("predictions.jsonl", {
                "timestamp_utc": registry.now_utc(), "roll_no": self.cfg.roll_no, "session_id": payload["session_id"],
                "event_id": eid, "attempt_no": sub["attempts"], "payload": payload, "http_status": r.status,
                "receipt": r.body if ok else None, "error": None if ok else (r.error or f"HTTP {r.status}")})
            if ok:
                sub["receipt"] = r.body
                self.ev.save_submission(eid, sub)
                metrics.PREDICTIONS.labels(payload["status"]).inc()
                metrics.EVENTS.labels(payload["status"]).inc()
                metrics.LAST_PROB.set(payload["probability_up"] if payload["probability_up"] is not None
                                      else float("nan"))
                with self.lock:
                    self.st["last_receipt_id"] = self.status["last_receipt_id"] = r.body["receipt_id"]
                    self.st["events"].setdefault(eid, {"status": payload["status"]})["accepted"] = True
                    self.save()
                self.status["state"] = "SUBMITTED"
                self.record(eid, "SUBMIT", "ACCEPTED", {"http_status": r.status, "receipt_id": r.body["receipt_id"],
                                                        "attempts": sub["attempts"]})
                return True
            metrics.SUBMISSION_FAILURES.inc()
            if not r.transient:  # 401/403 config, 409 closed/conflict, 422 contract: never blind-retry
                sub["final_error"] = {"http_status": r.status, "error": r.error}
                self.ev.save_submission(eid, sub)
                if r.status in (401, 403):
                    self._config_error("predictions", r)
                self.record(eid, "SUBMIT", "REJECTED", {"http_status": r.status, "error": r.error,
                                                        "attempts": sub["attempts"]})
                return False
            wait = r.retry_after(min(0.5 * 2 ** (sub["attempts"] - 1), 5.0))
            if deadline is None or self.client.now() + timedelta(seconds=wait + SUBMIT_MARGIN_S) > deadline:
                self.record(eid, "ERROR", "SUBMIT_DEADLINE", {"http_status": r.status, "error": r.error,
                                                              "attempts": sub["attempts"]})
                return False  # stays pending: an identical retry is still allowed
            self.sleep(wait)

    def _post_event(self, eid, sub):
        """Everything that must not delay the prediction: evidence, outcomes, drift episode, retraining."""
        if sub.get("post_done"):
            return
        payload, ctx = sub["payload"], sub["ctx"]
        self.record(eid, "FETCH", "OK", {"rows": ctx["rows"], "snapshot": ctx["snapshot"],
                                         "data_sha256": payload["data_sha256"]})
        self.record(eid, "VALIDATE", "PASSED" if not ctx["n_issues"] else "FAILED",
                    {"invalid_rows": ctx["n_issues"], "new_invalid_rows": ctx["new_issues"],
                     "issues": ctx["issues"][:10], "valid_rows": ctx["valid_rows"]})
        dr = ctx["drift"]
        drift_eid = self.record(eid, "DRIFT_CHECK", "DETECTED" if dr["detected"] else "OK",
                                {"statistic": dr["statistic"], "threshold": dr["threshold"],
                                 "window": dr["data"].get("window"), "data": dr["data"],
                                 "performance": dr["performance"], "thresholds": dr["thresholds"]})
        self._record_decision(eid, payload)
        with self.lock:
            if payload["status"] == "PREDICTED" and sub.get("receipt"):
                self.st["open_predictions"].append({"event_id": eid, "as_of": payload["as_of"],
                                                    "target_date": payload["target_date"],
                                                    "p": payload["probability_up"], "base": ctx["baseline"]})
            self._settle()
            if dr["detected"] and not self.st["drift_active"]:
                self.st["drift_active"] = True  # a new actionable alert: always retrain
                self.st["pending_retrain"] = {"trigger_evidence_id": drift_eid, "event_id": eid, "failures": 0,
                                             "reason": [k for k, v in {**dr["data"].get("flags", {}),
                                                                       **dr["performance"].get("flags", {})}.items()
                                                        if v]}
                self.record(eid, "RETRAIN_REQUESTED", "DRIFT", {"trigger_evidence_id": drift_eid,
                                                                "flags": self.st["pending_retrain"]["reason"]})
            elif not dr["detected"]:
                self.st["drift_active"] = False
            sub["post_done"] = True
            self.ev.save_submission(eid, sub)
            self.save()
        if self.st["pending_retrain"]:
            self.start_retrain()
        if self.sync:
            self.flush_evidence()

    def _settle(self):
        """Mature outcomes once the target-date bar is known (valid)."""
        h, still = self.st["history"], []
        for o in self.st["open_predictions"]:
            if o["target_date"] in h and o["as_of"] in h:
                y = int(h[o["target_date"]]["close"] > h[o["as_of"]]["close"])
                self.st["outcomes"].append({**o, "y": y})
            else:
                still.append(o)
        self.st["open_predictions"] = still
        out = self.st["outcomes"]
        metrics.MATURED.set(len(out))
        if out:
            metrics.ROLLING_BRIER.labels("model").set(float(np.mean([(o["p"] - o["y"]) ** 2 for o in out])))
            metrics.ROLLING_BRIER.labels("baseline").set(float(np.mean([(o["base"] - o["y"]) ** 2 for o in out])))

    def _on_finished(self, s):
        self.status["state"] = "FINISHED"
        if self.st["finished"]:
            return
        r = self.client.bars(self.cfg.bars_limit)
        if r.status == 200 and isinstance(r.body, dict) and isinstance(r.body.get("bars"), list):
            self.ev.archive_snapshot("final", r.content)
            with self.lock:
                self.decide({"as_of": s.get("as_of")}, r.body["bars"], self.st["history"])  # merge final bar
        with self.lock:
            self._settle()
            dl = parse_ts(s.get("evidence_deadline_utc")) or datetime.now(timezone.utc) + EVIDENCE_GRACE
            self.st["evidence_deadline"] = dl.strftime("%Y-%m-%dT%H:%M:%SZ")
            self.st["finished"] = True
            self.save()
        perf = self.performance()
        registry.write_json_atomic(self.ev.root / "performance.json", perf)
        self.record(None, "VALIDATE", "SESSION_FINISHED", perf, central=False)

    def performance(self):
        out, events = self.st["outcomes"], self.st["events"]
        perf = {"events": len(events), "accepted": sum(v["accepted"] for v in events.values()),
                "predicted": sum(v["accepted"] and v["status"] == "PREDICTED" for v in events.values()),
                "matured": len(out)}
        perf["coverage"] = perf["predicted"] / perf["events"] if perf["events"] else None
        if out:
            p, b, y = (np.array([o[k] for o in out], dtype=float) for k in ("p", "base", "y"))
            pred = (p > 0.5).astype(int)
            perf.update(accuracy=float(np.mean(pred == y)), brier=float(np.mean((p - y) ** 2)),
                        baseline_brier=float(np.mean((b - y) ** 2)))
            if len(set(y)) == 2:
                perf["balanced_accuracy"] = float(np.mean([np.mean(pred[y == c] == c) for c in (0, 1)]))
        return perf

    # ---------- retraining ----------
    def start_retrain(self):
        if self.sync:
            self._retrain()
        elif not self.train_lock.locked():
            threading.Thread(target=self._retrain, name="retrain", daemon=True).start()

    def _retrain(self):
        from src import train
        if not self.train_lock.acquire(blocking=False):
            return
        self.status["retraining"] = True
        try:
            with self.lock:
                pr = self.st["pending_retrain"]
                bars = sorted(self.st["history"].values(), key=lambda b: b["date"])
            if not pr:
                return
            old = self.serving[1] if self.serving else None
            eid = pr["event_id"]
            try:
                res = train.train(bars, trigger="drift", trigger_evidence_id=pr["trigger_evidence_id"],
                                  d=self.model_dir, evidence=self.ev.root)
            except Exception as e:  # noqa: BLE001 - incumbent keeps serving; retried
                log.exception("retraining failed")
                metrics.RETRAINS.labels("failed").inc()
                self.record(eid, "TRAIN", "FAILED", {"error": f"{type(e).__name__}: {e}",
                                                     "trigger_evidence_id": pr["trigger_evidence_id"]})
                with self.lock:
                    pr["failures"] += 1
                    if pr["failures"] >= MAX_RETRAIN_FAILURES:
                        self.st["pending_retrain"] = None
                    self.save()
                return
            if res["status"] == "blocked":
                metrics.RETRAIN_BLOCKED.inc()
                self.record(eid, "TRAIN", "BLOCKED", {**res, "note": "retried automatically on later events"})
                return  # pending stays: resumes once enough labeled data is visible
            for att in [res] + ([res["fallback"]] if res.get("fallback") else []):
                self._record_attempt(eid, att, old)
            with self.lock:
                self.st["pending_retrain"] = None
                self.save()
        finally:
            self.status["retraining"] = False
            self.train_lock.release()

    def _record_attempt(self, eid, att, old):
        trig = att["trigger_evidence_id"]
        self.record(eid, "TRAIN", "COMPLETED", {
            "candidate_version": att["version"], "role": att["role"], "trigger_evidence_id": trig,
            "data_version": att["data_version"], "data_sha256": att["data_sha256"],
            "label_cutoff": att["trained_through"], "labeled_rows": att["labeled_rows"], "C": att["C"],
            "w": att["w"], "mlflow_run_id": att["mlflow_run_id"]})
        self.record(eid, "QUALITY_CHECK", "PASSED" if att["gate"]["passed"] else "FAILED", {
            "candidate_version": att["version"], "candidate_metrics": att["metrics"],
            "comparison": att["comparison"], "checks": att["gate"]["checks"]})
        if att["status"] == "promoted":
            new = self.reload_model()
            metrics.RETRAINS.labels("promoted").inc()
            self.record(eid, "PROMOTE", "DEPLOYED", {
                "old_version": old and old["version"], "old_sha256": old and old["sha256"],
                "new_version": att["version"], "new_sha256": att["sha256"],
                "serving_version": new and new[1]["version"], "serving_sha256": new and new[1]["sha256"],
                "trigger_evidence_id": trig})
        else:
            metrics.RETRAINS.labels("rejected").inc()
            self.record(eid, "REJECT", "NOT_DEPLOYED", {
                "candidate_version": att["version"], "serving_version": self.model_version,
                "failed_checks": [c["name"] for c in att["gate"]["checks"] if not c["passed"]],
                "trigger_evidence_id": trig})

    # ---------- central evidence delivery ----------
    def flush_evidence(self):
        """Send pending evidence envelopes once each; transient failures stay pending."""
        dl = parse_ts(self.st["evidence_deadline"])
        pending = self.ev.pending_outbox()
        for path, rec in pending:
            if dl and self.client.now() > dl:
                break
            r = self.client.post_evidence(rec["payload"])
            rec["attempts"] += 1
            ok = r.status in (200, 201) and isinstance(r.body, dict) and r.body.get("receipt_id")
            if ok:
                rec["receipt"] = r.body
            elif not r.transient:
                rec["final_error"] = {"http_status": r.status, "error": r.error}
            if not ok:
                metrics.EVIDENCE_FAILURES.inc()
            registry.write_json_atomic(path, rec)
            self.ev.append("agent_receipts.jsonl", {"timestamp_utc": registry.now_utc(), "payload": rec["payload"],
                                                    "http_status": r.status, "receipt": r.body if ok else None,
                                                    "error": None if ok else (r.error or f"HTTP {r.status}")})
            if r.status == 429 or r.status is None:
                break  # back off; next flush continues
        metrics.EVIDENCE_PENDING.set(len(self.ev.pending_outbox()))

    def _evidence_loop(self):
        while not self.stop.is_set():
            try:
                self.flush_evidence()
            except Exception:  # noqa: BLE001
                log.exception("evidence delivery failed")
            dl = parse_ts(self.st["evidence_deadline"])
            if dl and self.client.now() > dl:
                log.info("evidence cutoff reached")
                return
            self.stop.wait(2.0)

    def run(self):
        if not self.cfg.replay:
            try:
                self.run_offline()
            except Exception as e:  # noqa: BLE001
                log.exception("offline run failed")
                self.status["state"] = "ERROR"
                self.record(None, "ERROR", "OFFLINE_FAILED", {"error": f"{type(e).__name__}: {e}"})
            return
        threading.Thread(target=self._evidence_loop, name="evidence", daemon=True).start()
        while not self.stop.is_set() and not self.st["finished"]:
            try:
                wait = self.tick()
            except Exception as e:  # noqa: BLE001 - keep listening
                log.exception("tick failed")
                self.status["state"] = "ERROR"
                self.record(self.status["last_event_id"], "ERROR", "TICK_FAILED",
                            {"error": f"{type(e).__name__}: {e}"}, central=False)
                wait = self.cfg.poll_seconds
            self.stop.wait(wait)
        log.info("prediction polling stopped (finished=%s)", self.st["finished"])
