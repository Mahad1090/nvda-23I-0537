"""Data drift (valid bars only) and performance drift/bias (matured predictions only).

Frozen thresholds, calibrated on the 2013-2018 development history (989 rolling windows):
the data-drift rules together raise ~1 alarm episode per 141 trading days on that history
(each episode triggers one gated retrain). On the 2017-18 reference a 3x volatility shift is
detected within 5 days and a 2x shift once it fills the 20-day window.
"""
import numpy as np

WINDOW = 20          # recent trading days compared ...
REFERENCE = 250      # ... against the ~1 trading year before them
VOL_RATIO_HIGH = 2.0
VOL_RATIO_LOW = 0.4
MEAN_Z = 3.0         # |mean return shift| in standard errors of the reference
VOLUME_SHIFT = 2.0   # |mean log-volume shift| in reference standard deviations (volume is autocorrelated)
PERF_MIN_MATURED = 15
PERF_WINDOW = 20
BRIER_GAP = 0.05     # model Brier worse than baseline Brier by more than this on matured outcomes
BIAS_GAP = 0.25      # |mean predicted p - realised UP rate|

THRESHOLDS = {"window": WINDOW, "reference": REFERENCE, "vol_ratio_high": VOL_RATIO_HIGH,
              "vol_ratio_low": VOL_RATIO_LOW, "mean_z": MEAN_Z, "volume_shift": VOLUME_SHIFT,
              "perf_min_matured": PERF_MIN_MATURED, "perf_window": PERF_WINDOW, "brier_gap": BRIER_GAP,
              "bias_gap": BIAS_GAP}


def data_drift(df):
    """df: valid bars sorted by date. Uses only the last WINDOW+REFERENCE+1 rows."""
    if len(df) < WINDOW + REFERENCE + 1:
        return {"sufficient": False, "rows": len(df), "detected": False}
    tail = df.iloc[-(WINDOW + REFERENCE + 1):]
    r = np.diff(np.log(tail["close"].to_numpy(dtype=float)))
    lv = np.log(tail["volume"].to_numpy(dtype=float)[1:] + 1.0)
    rec, ref, vrec, vref = r[-WINDOW:], r[:-WINDOW], lv[-WINDOW:], lv[:-WINDOW]
    ref_sd = ref.std(ddof=1)
    vol_ratio = float(rec.std(ddof=1) / ref_sd) if ref_sd > 0 else float("inf")
    mean_z = float(abs(rec.mean() - ref.mean()) / (ref_sd / np.sqrt(WINDOW))) if ref_sd > 0 else 0.0
    vref_sd = vref.std(ddof=1)
    volume_shift = float(abs(vrec.mean() - vref.mean()) / vref_sd) if vref_sd > 0 else (
        0.0 if vrec.mean() == vref.mean() else float("inf"))
    flags = {"vol_ratio": not VOL_RATIO_LOW <= vol_ratio <= VOL_RATIO_HIGH, "mean_z": mean_z > MEAN_Z,
             "volume_shift": volume_shift > VOLUME_SHIFT}
    return {"sufficient": True, "vol_ratio": vol_ratio, "mean_z": mean_z, "volume_shift": volume_shift,
            "flags": flags, "detected": any(flags.values()),
            "window": [str(tail["date"].iloc[-WINDOW]), str(tail["date"].iloc[-1])]}


def performance_drift(outcomes):
    """outcomes: matured [{'p': model prob, 'base': baseline prob, 'y': 0/1}] in time order."""
    recent = outcomes[-PERF_WINDOW:]
    if len(recent) < PERF_MIN_MATURED:
        return {"sufficient": False, "matured": len(recent), "detected": False}
    p = np.array([o["p"] for o in recent])
    b = np.array([o["base"] for o in recent])
    y = np.array([o["y"] for o in recent])
    brier, base_brier = float(np.mean((p - y) ** 2)), float(np.mean((b - y) ** 2))
    bias = float(p.mean() - y.mean())
    flags = {"brier_gap": brier - base_brier > BRIER_GAP, "bias": abs(bias) > BIAS_GAP}
    return {"sufficient": True, "matured": len(recent), "model_brier": brier, "baseline_brier": base_brier,
            "bias": bias, "flags": flags, "detected": any(flags.values())}


def check(df, outcomes):
    d, p = data_drift(df), performance_drift(outcomes)
    stat = d.get("vol_ratio")
    return {"detected": bool(d["detected"] or p["detected"]), "statistic": stat,
            "threshold": [VOL_RATIO_LOW, VOL_RATIO_HIGH], "data": d, "performance": p, "thresholds": THRESHOLDS}
