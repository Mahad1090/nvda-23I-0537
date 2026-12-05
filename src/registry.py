"""File-based model registry: versioned artifacts, serving pointer, promotion history, verified fallback.

Layout under MODEL_DIR: registry.json, nvda-vN/model.joblib, nvda-vN/meta.json.
Paths in the registry are relative to MODEL_DIR so the same registry works locally and in the container.
"""
import hashlib
import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib

log = logging.getLogger(__name__)


def model_dir():
    return Path(os.environ.get("MODEL_DIR") or "models")


def now_utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.chmod(tmp, 0o644)  # mkstemp creates 0600; artifacts must be readable by other users (container, evaluator)
    os.replace(tmp, path)


def load(d=None):
    p = Path(d or model_dir()) / "registry.json"
    if not p.exists():
        return {"serving": None, "versions": {}, "history": []}
    return json.loads(p.read_text(encoding="utf-8"))


def _save(reg, d):
    write_json_atomic(Path(d) / "registry.json", reg)


def next_version(d=None):
    nums = [int(v.rsplit("v", 1)[1]) for v in load(d)["versions"]]
    return f"nvda-v{max(nums, default=0) + 1}"


def add_version(model, meta, d=None):
    """Persist a candidate artifact; returns meta with path and sha256 filled in."""
    d = Path(d or model_dir())
    v = meta["version"]
    (d / v).mkdir(parents=True, exist_ok=False)  # versions are immutable
    joblib.dump(model, d / v / "model.joblib")
    meta = {**meta, "path": f"{v}/model.joblib", "sha256": sha256_file(d / v / "model.joblib"),
            "status": "candidate"}
    write_json_atomic(d / v / "meta.json", meta)
    reg = load(d)
    reg["versions"][v] = meta
    _save(reg, d)
    return meta


def _record(reg, action, version, reason, **extra):
    reg["history"].append({"timestamp_utc": now_utc(), "action": action, "version": version,
                           "previous_serving": reg["serving"], "reason": reason, **extra})


def promote(version, reason, d=None):
    d = Path(d or model_dir())
    reg = load(d)
    _record(reg, "PROMOTE", version, reason)
    reg["versions"][version]["status"] = "promoted"
    reg["serving"] = version
    _save(reg, d)


def reject(version, reason, d=None):
    d = Path(d or model_dir())
    reg = load(d)
    _record(reg, "REJECT", version, reason)
    reg["versions"][version]["status"] = "rejected"
    _save(reg, d)


def _promoted_before(reg, version):
    """Previously promoted versions, newest first, excluding `version`."""
    seen = []
    for h in reversed(reg["history"]):
        v = h["version"]
        if h["action"] in ("PROMOTE", "ROLLBACK", "FALLBACK") and v != version and v not in seen:
            seen.append(v)
    return seen


def _verified(d, meta):
    p = Path(d) / meta["path"]
    return p.exists() and sha256_file(p) == meta["sha256"]


def rollback(reason, d=None):
    """Serve the most recent earlier promoted version whose artifact still verifies."""
    d = Path(d or model_dir())
    reg = load(d)
    for v in _promoted_before(reg, reg["serving"]):
        if _verified(d, reg["versions"][v]):
            _record(reg, "ROLLBACK", v, reason)
            reg["serving"] = v
            _save(reg, d)
            return v
    return None


def load_eligible(as_of, d=None):
    """Newest verified promoted model whose training cutoff is <= as_of, so no later data is ever used.
    The serving pointer is not changed."""
    d = Path(d or model_dir())
    reg = load(d)
    if reg["serving"] is None:
        return None
    for v in [reg["serving"]] + _promoted_before(reg, reg["serving"]):
        meta = reg["versions"][v]
        if meta["trained_through"] <= as_of and _verified(d, meta):
            return joblib.load(Path(d) / meta["path"]), meta
    return None


def load_serving(d=None):
    """Return (model, meta) for the serving version, falling back to an earlier verified version
    if the artifact is missing or its SHA-256 does not match. None if no usable model."""
    d = Path(d or model_dir())
    reg = load(d)
    if reg["serving"] is None:
        return None
    for v in [reg["serving"]] + _promoted_before(reg, reg["serving"]):
        meta = reg["versions"][v]
        if _verified(d, meta):
            if v != reg["serving"]:
                log.error("serving model %s failed integrity check, falling back to %s", reg["serving"], v)
                _record(reg, "FALLBACK", v, f"integrity check failed for {reg['serving']}")
                reg["versions"][reg["serving"]]["status"] = "corrupt"
                reg["serving"] = v
                _save(reg, d)
            return joblib.load(Path(d) / meta["path"]), meta
        log.error("model %s missing or hash mismatch", v)
    return None
