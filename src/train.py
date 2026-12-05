"""Train a candidate, evaluate it out-of-sample, gate it, and promote or reject it.

Usage: python -m src.train --data data/nvda.csv [--trigger manual]
"""
import argparse
import fcntl
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from src import registry
from src.data import canonical_sha256, load_csv, validate_bars
from src.features import FEATURES, baseline_prob, build_features, make_labels
from src.model import BaselineBlend

log = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[1]

# Frozen policy (justified in DECISIONS.md). Runtime config cannot change these.
MIN_LABELED_ROWS = 300   # >= 1 year of trading days after 60-day feature warm-up
HOLDOUT_FRAC = 0.2       # most recent 20% never used for model selection
MIN_HOLDOUT = 60         # Brier on fewer days is too noisy to gate on
C_GRID = (0.001, 0.01, 0.1, 1.0)
W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)  # weight on logistic regression vs baseline
CV_FOLDS = 5             # expanding-window walk-forward folds on the pre-holdout part
MIN_COMPARABLE = 60      # holdout days out-of-sample for the incumbent needed to compare
INCUMBENT_TOL = 0.002    # newer model may replace incumbent if not worse by more than this (noise level)
EPS = 1e-9               # float tolerance: w=0 reproduces the baseline exactly
EXPERIMENT = "nvda-direction"


def labeled_dataset(df):
    X, y, base = build_features(df), make_labels(df), baseline_prob(df)
    m = X.notna().all(axis=1) & y.notna()
    return X[m], y[m].astype(int), base[m], df["date"][m]


def select_params(X, y):
    """Choose (C, w) by mean Brier over expanding-window walk-forward folds."""
    losses = {(C, w): [] for C in C_GRID for w in W_GRID}
    for tr, te in TimeSeriesSplit(n_splits=CV_FOLDS).split(X):
        for C in C_GRID:
            m = BaselineBlend(C=C).fit(X.iloc[tr], y.iloc[tr])
            for w in W_GRID:
                m.w = w
                losses[(C, w)].append(brier_score_loss(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]))
    scores = {k: float(np.mean(v)) for k, v in losses.items()}
    return min(scores, key=scores.get), scores


def classification_metrics(y, p):
    m = {"brier": brier_score_loss(y, p), "log_loss": log_loss(y, p, labels=[0, 1]),
         "accuracy": accuracy_score(y, p > 0.5), "up_rate": float(np.mean(y)), "n": len(y)}
    if len(set(y)) == 2:
        m["balanced_accuracy"] = balanced_accuracy_score(y, p > 0.5)
        m["roc_auc"] = roc_auc_score(y, p)
    return {k: float(v) for k, v in m.items()}


def quality_gate(n_holdout, probs, cand_brier, baseline_brier, cand_brier_cmp=None, incumbent_brier=None):
    """Pure function: every check must pass for promotion."""
    checks = [
        {"name": "holdout_size", "value": n_holdout, "threshold": MIN_HOLDOUT, "passed": n_holdout >= MIN_HOLDOUT},
        {"name": "probabilities_valid", "value": bool(all(math.isfinite(p) and 0 <= p <= 1 for p in probs)),
         "threshold": True, "passed": bool(all(math.isfinite(p) and 0 <= p <= 1 for p in probs))},
        {"name": "not_worse_than_baseline", "value": cand_brier, "threshold": baseline_brier,
         "passed": cand_brier <= baseline_brier + EPS},
    ]
    if incumbent_brier is not None:
        checks.append({"name": "not_worse_than_incumbent", "value": cand_brier_cmp,
                       "threshold": incumbent_brier + INCUMBENT_TOL,
                       "passed": cand_brier_cmp <= incumbent_brier + INCUMBENT_TOL})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def data_version_of(path, data_sha):
    """DVC tag if the file matches a recorded snapshot (DVC md5 = file md5), else a content id."""
    if path:
        md5 = hashlib.md5(Path(path).read_bytes()).hexdigest()
        manifest = REPO / "evidence" / "data_manifest.json"
        if manifest.exists():
            for v in json.loads(manifest.read_text())["versions"]:
                if v["dvc_md5"] == md5:
                    return v["tag"], md5
        return f"snapshot-{(data_sha or md5)[:12]}", md5
    return f"snapshot-{(data_sha or 'unknown')[:12]}", None


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("GIT_SHA") or "unknown"


def train(bars, d=None, **kw):
    """Run one training attempt. Returns a result dict; status in promoted|rejected|blocked.
    Serialised across processes (agent retrain vs. `make train`) so versions and the registry never race."""
    d = Path(d or registry.model_dir())
    d.mkdir(parents=True, exist_ok=True)
    with open(d / ".train.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _train(bars, d=d, **kw)


def _train(bars, data_path=None, trigger="manual", trigger_evidence_id=None, d=None, evidence=None):
    evidence = Path(evidence or os.environ.get("EVIDENCE_PATH") or "evidence")
    df, issues = validate_bars(bars)
    data_sha = canonical_sha256(bars)
    data_version, data_md5 = data_version_of(data_path, data_sha)
    X, y, base, dates = labeled_dataset(df)
    result = {"trigger": trigger, "trigger_evidence_id": trigger_evidence_id, "data_version": data_version,
              "data_sha256": data_sha, "labeled_rows": len(y), "invalid_rows": len(issues)}
    if len(y) < MIN_LABELED_ROWS:
        return {**result, "status": "blocked", "reason": "INSUFFICIENT_DATA",
                "threshold": MIN_LABELED_ROWS}

    n_hold = max(MIN_HOLDOUT, int(len(y) * HOLDOUT_FRAC))
    Xd, yd, Xh, yh = X.iloc[:-n_hold], y.iloc[:-n_hold], X.iloc[-n_hold:], y.iloc[-n_hold:]
    base_brier = float(brier_score_loss(yh, base.iloc[-n_hold:]))
    const_brier = float(brier_score_loss(yh, np.full(len(yh), yd.mean())))
    (C, w), cv = select_params(Xd, yd)
    incumbent = registry.load_serving(d)
    lineage = {"data_version": data_version, "data_sha256": data_sha, "data_md5": data_md5,
               "trigger": trigger, "trigger_evidence_id": trigger_evidence_id}

    def attempt(w, role):
        """Fit, evaluate on holdout, gate, register, log to MLflow, promote or reject."""
        cand = BaselineBlend(C=C, w=w).fit(Xd, yd)
        p = cand.predict_proba(Xh)[:, 1]
        m = {**classification_metrics(yh, p), "baseline_brier": base_brier, "constant_rate_brier": const_brier}
        cmp = {}
        if incumbent:
            inc_model, inc_meta = incumbent
            mask = (dates.iloc[-n_hold:] > inc_meta["trained_through"]).to_numpy()
            cmp = {"incumbent_version": inc_meta["version"], "comparable_rows": int(mask.sum())}
            if mask.sum() >= MIN_COMPARABLE:
                cmp["incumbent_brier"] = float(brier_score_loss(yh[mask], inc_model.predict_proba(Xh[mask])[:, 1]))
                cmp["candidate_brier_comparable"] = float(brier_score_loss(yh[mask], p[mask]))
        gate = quality_gate(len(yh), p, m["brier"], base_brier,
                            cmp.get("candidate_brier_comparable"), cmp.get("incumbent_brier"))
        # Passing config is refit on all labeled rows (recent data matters); failing candidate kept as evaluated.
        if gate["passed"]:
            model, last_pos = BaselineBlend(C=C, w=w).fit(X, y), df.index.get_loc(X.index[-1])
        else:
            model, last_pos = cand, df.index.get_loc(Xd.index[-1])
        trained_through = df["date"].iloc[last_pos + 1]  # label of the last fitted row uses the next close
        version = registry.next_version(d)
        with mlflow.start_run(run_name=version) as run:
            meta = registry.add_version(model, {
                "version": version, "role": role, "created_at": registry.now_utc(),
                "trained_through": trained_through, **lineage, "features": FEATURES, "C": C, "w": w,
                "metrics": m, "comparison": cmp, "gate": gate, "mlflow_run_id": run.info.run_id,
                "git_sha": git_sha()}, d)
            mlflow.log_params({"model": "BaselineBlend(StandardScaler+LogisticRegression)", "role": role,
                               "C": C, "w": w, "C_grid": list(C_GRID), "w_grid": list(W_GRID),
                               "cv_folds": CV_FOLDS, "features": ",".join(FEATURES), "n_train": len(yd),
                               "n_holdout": len(yh), "holdout_frac": HOLDOUT_FRAC, "min_holdout": MIN_HOLDOUT,
                               "incumbent_tol": INCUMBENT_TOL, "refit_on_all": gate["passed"]})
            mlflow.log_metrics({**{f"holdout_{k}": v for k, v in m.items()},
                                **{f"cv_brier_C{c}_w{wt}": s for (c, wt), s in cv.items()},
                                **{k: v for k, v in cmp.items() if isinstance(v, float)}})
            tags = {"model_version": version, "model_sha256": meta["sha256"], "trained_through": trained_through,
                    "role": role, "gate_passed": gate["passed"], "git_sha": meta["git_sha"], **lineage}
            mlflow.set_tags({k: v for k, v in tags.items() if v is not None})
            mlflow.log_artifacts(str(d / version), artifact_path="artifact")
            mlflow.log_dict(gate, "gate.json")
            mlflow.sklearn.log_model(model, "model", registered_model_name=EXPERIMENT,
                                     signature=infer_signature(Xh, p), input_example=Xh.head(2))
            mv = max(mlflow.MlflowClient().search_model_versions(f"run_id='{run.info.run_id}'"),
                     key=lambda v: int(v.version))
            if gate["passed"]:
                registry.promote(version, f"quality gate passed ({role})", d)
                serving = registry.load_serving(d)
                if not serving or serving[1]["version"] != version:
                    raise RuntimeError(f"promoted {version} but serving is {serving and serving[1]['version']}")
                mlflow.MlflowClient().set_registered_model_alias(EXPERIMENT, "serving", mv.version)
                mlflow.set_tag("deployment", "promoted")
                write_manifest(version, d, evidence, mv.version)
            else:
                failed = [c["name"] for c in gate["checks"] if not c["passed"]]
                registry.reject(version, "quality gate failed: " + ",".join(failed), d)
                mlflow.set_tag("deployment", "rejected")
        out = {**result, "status": "promoted" if gate["passed"] else "rejected", "role": role,
               "version": version, "sha256": meta["sha256"], "trained_through": trained_through, "C": C, "w": w,
               "metrics": m, "comparison": cmp, "gate": gate, "mlflow_run_id": run.info.run_id,
               "mlflow_model_version": mv.version, "serving": registry.load(d)["serving"]}
        evidence.mkdir(parents=True, exist_ok=True)
        with open(evidence / "mlflow_runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp_utc": registry.now_utc(), **out}) + "\n")
        return out

    import mlflow
    from mlflow.models import infer_signature
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or (REPO / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    res = attempt(w, "candidate")
    if res["status"] == "rejected" and incumbent is None and w != 0:
        # Never leave the service without a model: deploy the baseline-equivalent (w=0) through the same gate.
        res["fallback"] = attempt(0.0, "baseline_fallback")
        res["serving"] = res["fallback"]["serving"]
    return res


def write_manifest(version, d, evidence, mlflow_model_version):
    meta = registry.load(d)["versions"][version]
    registry.write_json_atomic(Path(evidence) / "model_manifest.json", {
        "model_version": version, "model_path": f"models/{meta['path']}", "model_sha256": meta["sha256"],
        "trained_through": meta["trained_through"], "dataset_sha256": meta["data_sha256"],
        "dataset_md5": meta["data_md5"], "dvc_revision": meta["data_version"],
        "mlflow_run_id": meta["mlflow_run_id"], "mlflow_registered_model": f"{EXPERIMENT}/{mlflow_model_version}",
        "validation_metrics": meta["metrics"], "comparison": meta["comparison"], "gate": meta["gate"],
        "git_sha": meta["git_sha"], "promoted_at": registry.now_utc()})


def replay_history():
    """In replay mode, the currently visible bars the agent has accumulated (None offline or before any poll)."""
    from src.config import ConfigError, load_config
    from src.evidence import Evidence
    try:
        cfg = load_config()
    except ConfigError:  # e.g. host-side `make train` without ROLL_NO: plain CSV training
        return None
    if not cfg.replay:
        return None
    p = Evidence(cfg.evidence_path, cfg.roll_no, cfg.session_id).state_path
    hist = json.loads(p.read_text(encoding="utf-8"))["history"] if p.exists() else {}
    if not hist:
        raise SystemExit(f"replay mode: no visible history yet in {p}")
    return sorted(hist.values(), key=lambda b: b["date"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV to train on (default: DATASET_PATH offline, visible replay history in replay)")
    ap.add_argument("--trigger", default="manual")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    bars = None if a.data else replay_history()
    path = None
    if bars is None:
        path = a.data or os.environ.get("DATASET_PATH") or "data/nvda.csv"
        bars = load_csv(path)
    r = train(bars, data_path=path, trigger=a.trigger)
    print(json.dumps(r, indent=2))
    sys.exit(0 if r["status"] in ("promoted", "rejected", "blocked") else 1)


if __name__ == "__main__":
    main()
