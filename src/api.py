"""Student-hosted REST API (port 8000). The agent starts automatically with the process.

uvicorn src.api:app --host 0.0.0.0 --port 8000
"""
import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.agent import Agent
from src.client import MarketClient
from src.config import ConfigError, load_config

log = logging.getLogger("api")


def create_app():
    st = {"agent": None, "error": None}
    connect_lock = threading.Lock()

    def start(agent):
        st["agent"], st["error"] = agent, None
        threading.Thread(target=agent.run, name="agent", daemon=True).start()
        log.info("agent started in %s mode", agent.cfg.data_mode)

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
            start(agent)
        yield
        if st["agent"]:
            st["agent"].stop.set()

    app = FastAPI(title="NVDA market intelligence", lifespan=lifespan)
    roll_no = lambda: st["agent"].cfg.roll_no if st["agent"] else (os.environ.get("ROLL_NO") or None)  # noqa: E731

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")

    @app.post("/connect")
    def connect(body: dict = Body(...)):
        """Point the running agent at the instructor's market API (replay mode) without a restart."""
        key = os.environ.get("CONNECT_KEY")
        if key and body.get("key") != key:
            return JSONResponse({"error": "invalid access key"}, 403)
        url = str(body.get("url") or "").strip().rstrip("/")
        url = url[:-3] if url.endswith("/v1") else url
        if not re.fullmatch(r"https?://[^\s/?#]+(/[^\s?#]*)?", url):
            return JSONResponse({"error": "enter an http(s) URL"}, 400)
        token = str(body.get("token") or os.environ.get("MARKET_API_TOKEN") or "none").strip()
        session = str(body.get("session_id") or "").strip()
        if not session:  # only the URL was given: take the session announced by the server
            r = MarketClient(url, token).session_info()
            if r.status != 200 or not isinstance(r.body, dict) or not r.body.get("session_id"):
                return JSONResponse({"error": f"could not read {url}/v1/session (HTTP {r.status})"}, 502)
            session = str(r.body["session_id"])
        try:
            cfg = load_config({**os.environ, "DATA_MODE": "replay", "MARKET_API_URL": url,
                               "MARKET_API_TOKEN": token, "SESSION_ID": session})
        except ConfigError as e:
            return JSONResponse({"error": str(e)}, 400)
        with connect_lock:
            if st["agent"]:
                st["agent"].stop.set()
            start(Agent(cfg))
        return {"connected": True, "url": url, "session_id": session, "mode": "replay"}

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
