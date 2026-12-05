"""Past-only, scale-free features and next-session labels. Used for both training and serving."""
import numpy as np
import pandas as pd

FEATURES = ["r1", "r2", "r5", "r20", "vol10", "vol20", "range", "body", "vz", "ma20", "up60"]
BASELINE_WINDOW = 60  # instructor baseline: last <=60 visible labels


def build_features(df):
    """Row t uses only rows <= t. Ratios/log-returns so price level and splits don't matter."""
    c, o, h, l = df["close"], df["open"], df["high"], df["low"]
    r = np.log(c).diff()
    lv = np.log(df["volume"].astype(float) + 1)
    lv_sd = lv.rolling(20).std()
    vz = ((lv - lv.rolling(20).mean()) / lv_sd).mask(lv_sd == 0, 0.0)  # flat volume -> no surprise
    return pd.DataFrame({
        "r1": r,
        "r2": r.shift(1),
        "r5": np.log(c / c.shift(5)),
        "r20": np.log(c / c.shift(20)),
        "vol10": r.rolling(10).std(),
        "vol20": r.rolling(20).std(),
        "range": (h - l) / c,
        "body": (c - o) / o,
        "vz": vz,
        "ma20": c / c.rolling(20).mean() - 1,
        "up60": _up(c).rolling(BASELINE_WINDOW).mean(),
    }, index=df.index)


def _up(c):
    """1 if close > previous close (ties DOWN), NaN for the first row."""
    return (c > c.shift(1)).astype(float).where(c.shift(1).notna())


def make_labels(df):
    """Label of row t: 1 if next valid close > close_t, else 0; last row NaN (unknown)."""
    nxt = df["close"].shift(-1)
    return (nxt > df["close"]).astype(float).where(nxt.notna())


def baseline_prob(df):
    """Instructor baseline at t: UP fraction of up to 60 labels visible at t, clipped to [0.05, 0.95]."""
    return _up(df["close"]).rolling(BASELINE_WINDOW, min_periods=1).mean().clip(0.05, 0.95)
