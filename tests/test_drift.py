from pathlib import Path

import numpy as np
import pytest

from src import drift
from src.data import load_csv, validate_bars
from tests.test_features import synthetic

CSV = Path(__file__).resolve().parents[1] / "data" / "nvda.csv"


def test_insufficient_history_not_detected():
    assert drift.data_drift(synthetic(100))["sufficient"] is False


def test_calm_series_not_detected():
    assert not drift.check(synthetic(400), [])["detected"]


@pytest.mark.parametrize("change", ["volatility", "volume"])
def test_shift_detected(change):
    df = synthetic(400)
    if change == "volatility":  # 3x volatility over the 20-day window
        r = np.diff(np.log(df["close"].to_numpy()))
        r[-20:] *= 3
        df["close"] = df["close"].iloc[0] * np.exp(np.concatenate([[0], np.cumsum(r)]))
        df["open"], df["high"], df["low"] = df["close"], df["close"], df["close"]
    else:
        df.loc[df.index[-20:], "volume"] *= 50
    d = drift.data_drift(df)
    assert d["detected"] and d["flags"]["vol_ratio" if change == "volatility" else "volume_shift"]


def test_false_alarm_rate_on_development_history():
    if not CSV.exists():
        pytest.skip("data/nvda.csv not pulled")
    df, _ = validate_bars(load_csv(CSV))
    n0 = drift.WINDOW + drift.REFERENCE + 1
    flags = [drift.data_drift(df.iloc[:k])["detected"] for k in range(n0, len(df) + 1, 3)]
    assert np.mean(flags) < 0.06  # calibrated: ~5% of days, ~1 episode / 141 days


def test_performance_drift_needs_matured_labels_and_flags_bad_model():
    bad = [{"p": 0.9, "base": 0.5, "y": 0}] * 20
    assert not drift.performance_drift(bad[:14])["sufficient"]
    pd_ = drift.performance_drift(bad)
    assert pd_["detected"] and pd_["flags"]["brier_gap"] and pd_["flags"]["bias"]
    ok = [{"p": 0.55, "base": 0.55, "y": y} for y in [0, 1] * 10]
    assert not drift.performance_drift(ok)["detected"]


@pytest.mark.parametrize("mult,days", [(3.0, 5), (2.0, 20)])
def test_detection_claims_on_real_history(mult, days):
    if not CSV.exists():
        pytest.skip("data/nvda.csv not pulled")
    df, _ = validate_bars(load_csv(CSV))
    r = np.diff(np.log(df["close"].to_numpy()))
    r[-days:] *= mult
    df["close"] = df["close"].iloc[0] * np.exp(np.concatenate([[0], np.cumsum(r)]))
    assert drift.data_drift(df)["flags"]["vol_ratio"]
