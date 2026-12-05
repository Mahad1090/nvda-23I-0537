import numpy as np
import pandas as pd
import pytest

from src.features import FEATURES, baseline_prob, build_features, make_labels


def synthetic(n=150, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    return pd.DataFrame({
        "date": pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d"),
        "open": open_, "high": np.maximum(open_, close) * 1.01, "low": np.minimum(open_, close) * 0.99,
        "close": close, "volume": rng.integers(1_000_000, 5_000_000, n),
    })


def test_features_use_only_past_rows():
    df = synthetic()
    full = build_features(df)
    for k in (61, 80, 149):
        # changing the future must not change any feature at or before k-1
        future_changed = df.copy()
        future_changed.loc[k:, ["open", "high", "low", "close"]] *= 3
        future_changed.loc[k:, "volume"] = 0
        pd.testing.assert_frame_equal(build_features(future_changed)[:k], full[:k])
        pd.testing.assert_frame_equal(build_features(df[:k]), full[:k])


def test_features_defined_after_warmup_and_scale_free():
    df = synthetic()
    f = build_features(df)
    assert list(f.columns) == FEATURES
    assert f.iloc[60:].notna().all().all()
    scaled = df.copy()
    scaled[["open", "high", "low", "close"]] *= 4  # e.g. a 4:1 split basis
    pd.testing.assert_frame_equal(build_features(scaled), f, atol=1e-12)


def test_flat_volume_gives_zero_not_nan():
    df = synthetic()
    df["volume"] = 0
    assert build_features(df)["vz"].iloc[60:].eq(0).all()


def test_labels_next_close_ties_down_last_unknown():
    df = pd.DataFrame({"close": [10.0, 11.0, 11.0, 9.0]})
    assert make_labels(df).tolist()[:3] == [1.0, 0.0, 0.0]
    assert np.isnan(make_labels(df).iloc[-1])


def test_baseline_matches_hand_calculation():
    df = pd.DataFrame({"close": [10.0, 11.0, 11.0, 12.0, 11.0]})
    b = baseline_prob(df)
    assert np.isnan(b.iloc[0])
    # transitions visible at t=4: up, tie(down), up, down -> 2/4
    assert b.iloc[1] == pytest.approx(0.95) and b.iloc[4] == pytest.approx(0.5)
    long = pd.DataFrame({"close": np.arange(1.0, 101.0)})  # all up: only last 60 count, clipped
    assert baseline_prob(long).iloc[-1] == pytest.approx(0.95)
