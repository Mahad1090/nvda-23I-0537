import json

import numpy as np
import pytest

from src import registry, train as tr
from src.features import FEATURES, build_features
from tests.test_features import synthetic


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    return {"d": tmp_path / "models", "evidence": tmp_path / "evidence"}


def bars(n, seed=0):
    return synthetic(n, seed).to_dict("records")


def baseline_beating(n):
    """Synthetic series with a weak mean-reversion signal a linear model can learn."""
    rng = np.random.default_rng(1)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = -0.3 * r[t - 1] + rng.normal(0, 0.02)
    close = 100 * np.exp(np.cumsum(r))
    df = synthetic(n)
    df["close"], df["open"] = close, close * np.exp(rng.normal(0, 0.003, n))
    df["high"] = df[["open", "close"]].max(axis=1) * 1.01
    df["low"] = df[["open", "close"]].min(axis=1) * 0.99
    return df.to_dict("records")


# ---- model ----
def test_blend_w0_is_exactly_the_instructor_baseline():
    from src.features import baseline_prob, make_labels
    from src.model import BaselineBlend
    df = synthetic(300)
    X = build_features(df)
    m = X.notna().all(axis=1)
    model = BaselineBlend(C=0.01, w=0.0).fit(X[m], make_labels(df)[m].fillna(0))
    np.testing.assert_array_equal(model.predict_proba(X[m])[:, 1], baseline_prob(df)[m].to_numpy())
    p1 = BaselineBlend(C=0.01, w=1.0).fit(X[m], make_labels(df)[m].fillna(0)).predict_proba(X[m])
    assert np.all((p1 >= 0) & (p1 <= 1)) and np.allclose(p1.sum(axis=1), 1)


# ---- quality gate (pure) ----
def test_gate_rejects_worse_than_baseline():
    g = tr.quality_gate(100, [0.5] * 100, cand_brier=0.26, baseline_brier=0.25)
    assert not g["passed"]


def test_gate_rejects_small_holdout_and_invalid_probs():
    assert not tr.quality_gate(59, [0.5] * 59, 0.2, 0.25)["passed"]
    assert not tr.quality_gate(100, [0.5] * 99 + [float("nan")], 0.2, 0.25)["passed"]
    assert not tr.quality_gate(100, [0.5] * 99 + [1.2], 0.2, 0.25)["passed"]


def test_gate_incumbent_tolerance():
    ok = tr.quality_gate(100, [0.5] * 100, 0.24, 0.25, cand_brier_cmp=0.2415, incumbent_brier=0.24)
    bad = tr.quality_gate(100, [0.5] * 100, 0.24, 0.25, cand_brier_cmp=0.2425, incumbent_brier=0.24)
    assert ok["passed"] and not bad["passed"]
    assert len(tr.quality_gate(100, [0.5] * 100, 0.24, 0.25)["checks"]) == 3  # no incumbent check


# ---- end-to-end lifecycle ----
def test_blocked_when_insufficient_data(env):
    r = tr.train(bars(200), **env)
    assert r["status"] == "blocked" and r["reason"] == "INSUFFICIENT_DATA"
    assert registry.load(env["d"])["serving"] is None


def test_promote_then_reject_keeps_incumbent(env, monkeypatch):
    data = baseline_beating(700)
    r1 = tr.train(data, **env)
    assert r1["status"] == "promoted" and r1["version"] == "nvda-v1"
    assert r1["trained_through"] == data[-1]["date"]  # label of last fitted row uses the final close
    model, meta = registry.load_serving(env["d"])
    p = model.predict_proba(build_features(synthetic(150))[FEATURES].iloc[[-1]])[0, 1]
    assert 0 <= p <= 1
    manifest = json.loads((env["evidence"] / "model_manifest.json").read_text())
    assert manifest["model_sha256"] == registry.sha256_file(env["d"] / "nvda-v1" / "model.joblib")
    assert manifest["mlflow_run_id"] == r1["mlflow_run_id"]

    real_gate = tr.quality_gate
    monkeypatch.setattr(tr, "quality_gate", lambda *a, **k: {**real_gate(*a, **k), "passed": False})
    r2 = tr.train(data, trigger="drift", trigger_evidence_id="e-1", **env)
    assert r2["status"] == "rejected" and r2["serving"] == "nvda-v1"
    assert registry.load_serving(env["d"])[1]["version"] == "nvda-v1"
    assert json.loads((env["evidence"] / "model_manifest.json").read_text())["model_version"] == "nvda-v1"
    runs = [json.loads(line) for line in (env["evidence"] / "mlflow_runs.jsonl").read_text().splitlines()]
    assert [x["status"] for x in runs] == ["promoted", "rejected"]


def test_failed_candidate_without_incumbent_deploys_baseline_fallback(env, monkeypatch):
    monkeypatch.setattr(tr, "select_params", lambda X, y: ((0.01, 1.0), {(0.01, 1.0): 0.25}))
    real_gate, calls = tr.quality_gate, []

    def fail_first(*a, **k):  # the ML candidate fails, the fallback is judged by the real gate
        calls.append(1)
        g = real_gate(*a, **k)
        return {**g, "passed": False} if len(calls) == 1 else g
    monkeypatch.setattr(tr, "quality_gate", fail_first)
    r = tr.train(bars(700), **env)
    assert r["status"] == "rejected" and r["version"] == "nvda-v1"
    fb = r["fallback"]
    assert fb["status"] == "promoted" and fb["role"] == "baseline_fallback" and fb["w"] == 0.0
    assert fb["metrics"]["brier"] == pytest.approx(fb["metrics"]["baseline_brier"], abs=1e-12)
    assert registry.load_serving(env["d"])[1]["version"] == "nvda-v2" == r["serving"]
    assert registry.load(env["d"])["versions"]["nvda-v1"]["status"] == "rejected"


def test_failed_candidate_with_incumbent_keeps_incumbent_no_fallback(env, monkeypatch):
    tr.train(baseline_beating(700), **env)  # some model serves (candidate or fallback)
    serving = registry.load(env["d"])["serving"]
    n = len(registry.load(env["d"])["versions"])
    real_gate = tr.quality_gate
    monkeypatch.setattr(tr, "quality_gate", lambda *a, **k: {**real_gate(*a, **k), "passed": False})
    r = tr.train(baseline_beating(700), **env)
    assert r["status"] == "rejected" and "fallback" not in r
    assert registry.load(env["d"])["serving"] == serving and len(registry.load(env["d"])["versions"]) == n + 1


def two_promoted(env, monkeypatch):
    data = baseline_beating(700)
    real_gate = tr.quality_gate  # force both through: these tests are about fallback, not the gate
    monkeypatch.setattr(tr, "quality_gate", lambda *a, **k: {**real_gate(*a, **k), "passed": True})
    tr.train(data[:600], **env)
    tr.train(data, **env)


def test_tampered_model_falls_back_and_rollback(env, monkeypatch):
    two_promoted(env, monkeypatch)
    reg = registry.load(env["d"])
    assert reg["serving"] == "nvda-v2", reg["history"]
    (env["d"] / "nvda-v2" / "model.joblib").write_bytes(b"tampered")
    _, meta = registry.load_serving(env["d"])
    assert meta["version"] == "nvda-v1"
    assert registry.load(env["d"])["history"][-1]["action"] == "FALLBACK"
    assert registry.rollback("test", env["d"]) is None  # nothing older than v1


def test_rollback_to_previous_version(env, monkeypatch):
    two_promoted(env, monkeypatch)
    assert registry.rollback("manual test", env["d"]) == "nvda-v1"
    assert registry.load_serving(env["d"])[1]["version"] == "nvda-v1"


def test_load_eligible_never_uses_a_model_trained_past_as_of(env, monkeypatch):
    two_promoted(env, monkeypatch)
    reg = registry.load(env["d"])
    v1, v2 = reg["versions"]["nvda-v1"]["trained_through"], reg["versions"]["nvda-v2"]["trained_through"]
    assert v1 < v2
    assert registry.load_eligible(v2, env["d"])[1]["version"] == "nvda-v2"
    assert registry.load_eligible(v1, env["d"])[1]["version"] == "nvda-v1"  # serving v2 is too new
    assert registry.load_eligible("1999-01-01", env["d"]) is None
    assert registry.load(env["d"])["serving"] == "nvda-v2"  # pointer untouched


def test_training_respects_chronology(env, monkeypatch):
    data = bars(700)
    seen = {}
    real_select = tr.select_params

    def spy(X, y):
        seen["max_index"] = X.index.max()
        return real_select(X, y)
    monkeypatch.setattr(tr, "select_params", spy)
    real_gate = tr.quality_gate
    monkeypatch.setattr(tr, "quality_gate", lambda *a, **k: {**real_gate(*a, **k), "passed": False})
    monkeypatch.setattr(tr, "W_GRID", (1.0,))  # smaller search, faster test
    r = tr.train(data, **env)
    # 60-day feature warm-up and the final row (next close unknown) never become training rows
    assert r["labeled_rows"] == 700 - 60 - 1
    n_hold = max(tr.MIN_HOLDOUT, int(r["labeled_rows"] * tr.HOLDOUT_FRAC))
    first_holdout = 700 - 1 - n_hold
    assert r["metrics"]["n"] == n_hold
    assert seen["max_index"] == first_holdout - 1  # model selection never saw a holdout row
    # the rejected candidate was fitted on rows < first_holdout: the last label it used is that day's close
    assert r["trained_through"] == data[first_holdout]["date"]
    assert r["status"] == "rejected" and "fallback" in r  # nothing serving -> baseline fallback attempted


def test_training_is_serialised_across_processes(env):
    import fcntl
    import threading
    env["d"].mkdir(parents=True)
    with open(env["d"] / ".train.lock", "w") as held:  # stands in for another process training
        fcntl.flock(held, fcntl.LOCK_EX)
        out = {}
        t = threading.Thread(target=lambda: out.update(r=tr.train(bars(200), **env)))
        t.start()
        t.join(0.5)
        assert t.is_alive() and not out, "training must wait for the lock"
    t.join(10)
    assert out["r"]["status"] == "blocked"


def test_make_train_in_replay_uses_visible_history(tmp_path, monkeypatch):
    hist = {b["date"]: b for b in bars(80)}
    state = tmp_path / "ev" / "state" / "s-1.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"history": dict(reversed(list(hist.items())))}))
    for k, v in {"ROLL_NO": "23I-0537", "DATA_MODE": "replay", "MARKET_API_URL": "https://x.example",
                 "MARKET_API_TOKEN": "t", "SESSION_ID": "s-1", "EVIDENCE_PATH": str(tmp_path / "ev")}.items():
        monkeypatch.setenv(k, v)
    got = tr.replay_history()
    assert [b["date"] for b in got] == sorted(hist)
    monkeypatch.setenv("DATA_MODE", "offline")
    assert tr.replay_history() is None
    monkeypatch.delenv("ROLL_NO")
    assert tr.replay_history() is None  # host-side make train without config: CSV training


def test_registry_files_are_world_readable(tmp_path):
    registry.write_json_atomic(tmp_path / "r.json", {"a": 1})
    assert (tmp_path / "r.json").stat().st_mode & 0o777 == 0o644
