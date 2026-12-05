"""Runtime configuration from environment variables (see .env.example)."""
import os
from dataclasses import dataclass


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Config:
    roll_no: str
    data_mode: str
    dataset_path: str
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: str
    model_dir: str

    @property
    def replay(self):
        return self.data_mode == "replay"


def load_config(env=None):
    env = os.environ if env is None else env
    g = lambda k, d="": (env.get(k) or d).strip()  # noqa: E731
    errors = []
    roll = g("ROLL_NO")
    if not roll:
        errors.append("ROLL_NO is required")
    mode = g("DATA_MODE").lower()
    if not mode:  # an instructor .env may carry only the replay credentials: never silently skip the replay
        mode = "replay" if all(g(k) for k in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID")) else "offline"
    if mode not in ("offline", "replay"):
        errors.append(f"DATA_MODE must be offline or replay, got {mode!r}")
    try:
        poll = float(g("POLL_SECONDS", "5"))
        if not poll > 0:
            raise ValueError
    except ValueError:
        errors.append("POLL_SECONDS must be a positive number")
        poll = 5.0
    try:
        limit = int(g("BARS_LIMIT", "750"))
        if not 1 <= limit <= 1500:
            raise ValueError
    except ValueError:
        errors.append("BARS_LIMIT must be an integer 1-1500")
        limit = 750
    cfg = Config(roll_no=roll, data_mode=mode, dataset_path=g("DATASET_PATH", "data/nvda.csv"),
                 market_api_url=g("MARKET_API_URL").rstrip("/"), market_api_token=g("MARKET_API_TOKEN"),
                 session_id=g("SESSION_ID"), poll_seconds=poll, bars_limit=limit,
                 evidence_path=g("EVIDENCE_PATH", "evidence"), model_dir=g("MODEL_DIR", "models"))
    if cfg.replay:
        missing = [k for k, v in (("MARKET_API_URL", cfg.market_api_url), ("MARKET_API_TOKEN", cfg.market_api_token),
                                  ("SESSION_ID", cfg.session_id)) if not v]
        if missing:
            errors.append("replay mode requires " + ", ".join(missing))
        if cfg.market_api_url.endswith("/v1"):
            errors.append("MARKET_API_URL must be the base URL without /v1")
    if errors:
        raise ConfigError("; ".join(errors))
    return cfg
