"""HTTP client for the instructor market API (bearer auth, timeouts, server-clock skew)."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import requests

TIMEOUT = (3.05, 10)  # connect, read seconds


@dataclass
class Resp:
    status: int | None          # None = transport error
    body: object = None
    headers: dict = field(default_factory=dict)
    content: bytes = b""
    error: str | None = None

    @property
    def transient(self):
        return self.status is None or self.status == 429 or self.status >= 500

    def retry_after(self, default):
        try:
            return max(0.0, float(self.headers.get("Retry-After")))
        except (TypeError, ValueError):
            return default


class MarketClient:
    def __init__(self, base_url, token):
        self.base = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {token}"
        self.skew = timedelta(0)  # server time is authoritative

    def _call(self, method, path, **kw):
        try:
            r = self.session.request(method, self.base + path, timeout=TIMEOUT, **kw)
        except requests.RequestException as e:
            return Resp(None, error=f"{type(e).__name__}: {e}")
        if r.headers.get("Date"):
            try:
                self.skew = parsedate_to_datetime(r.headers["Date"]) - datetime.now(timezone.utc)
            except (TypeError, ValueError):
                pass
        try:
            body = r.json()
        except ValueError:
            body = None
        err = None if r.status_code < 400 else (
            f"{body.get('error_code')}: {body.get('message')}" if isinstance(body, dict) else r.text[:200])
        return Resp(r.status_code, body, dict(r.headers), r.content, err)

    def now(self):
        return datetime.now(timezone.utc) + self.skew

    def session_info(self):
        return self._call("GET", "/v1/session")

    def bars(self, limit):
        return self._call("GET", "/v1/bars", params={"limit": limit})

    def post_prediction(self, payload):
        return self._call("POST", "/v1/predictions", json=payload)

    def post_evidence(self, payload):
        return self._call("POST", "/v1/agent-events", json=payload)
