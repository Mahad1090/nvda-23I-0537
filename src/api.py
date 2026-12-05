"""Student-hosted REST API (port 8000). The agent starts automatically with the process.

uvicorn src.api:app --host 0.0.0.0 --port 8000
"""
import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.agent import Agent
from src.config import load_config

log = logging.getLogger("api")


def create_app():
    st = {"agent": None, "error": None}

    @asynccontextmanager
    async def lifespan(app):
        logging.basicConfig(level=(os.environ.get("LOG_LEVEL") or "INFO").upper(),
                            format="%(asctime)s %(levelname)s %(name)s %(message)s")
        try:
            agent = Agent(load_config())
        except Exception as e:  # noqa: BLE001 - keep serving /health and explain via /ready
            st["error"] = f"{type(e).__name__}: {e}"
            log.error("agent not started: %s", st["error"])
        else:
            st["agent"] = agent
            threading.Thread(target=agent.run, name="agent", daemon=True).start()
            log.info("agent started in %s mode", agent.cfg.data_mode)
        yield
        if st["agent"]:
            st["agent"].stop.set()

    app = FastAPI(title="NVDA market intelligence", lifespan=lifespan)
    roll_no = lambda: st["agent"].cfg.roll_no if st["agent"] else (os.environ.get("ROLL_NO") or None)  # noqa: E731

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": roll_no()}

    @app.get("/ready")
    def ready():
        a = st["agent"]
        evidence_ok = bool(a) and os.access(a.ev.root, os.W_OK)
        ok = bool(a) and evidence_ok and a.ready()
        body = {"ready": ok, "model_version": a.model_version if a else None}
        if not ok:
            body["reason"] = st["error"] or ("evidence path not writable" if a and not evidence_ok
                                             else f"agent state {a.status['state']}, model "
                                                  f"{'loaded' if a and a.serving else 'missing'}")
        return JSONResponse(body, 200 if ok else 503)

    @app.get("/prediction/latest")
    def latest():
        a = st["agent"]
        if not a or a.latest is None:
            return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"}, 404)
        return a.latest

    @app.get("/metrics")
    def prom():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def status():
        a = st["agent"]
        if a:
            return a.agent_status()
        return {"roll_no": roll_no(), "last_event_id": None, "state": "CONFIG_ERROR", "last_action": None,
                "model_version": None, "drift_detected": False, "last_receipt_id": None, "error": st["error"]}

    return app


app = create_app()
