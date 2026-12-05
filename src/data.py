"""Load, validate and hash NVDA daily bars (CSV or API snapshot)."""
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import date

import pandas as pd

REQUIRED = ["date", "open", "high", "low", "close", "volume"]
PRICES = ["open", "high", "low", "close"]


def _num(s):
    for cast in (int, float):
        try:
            return cast(s)
        except (TypeError, ValueError):
            pass
    return None  # unparsable -> validation rejects it


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: (v if k == "date" else _num(v)) for k, v in row.items() if k in REQUIRED}
                for row in csv.DictReader(f)]


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _row_issue(b):
    if not isinstance(b, dict) or any(k not in b for k in REQUIRED):
        return "missing field"
    try:
        date.fromisoformat(b["date"])
        if len(b["date"]) != 10:
            raise ValueError
    except (TypeError, ValueError):
        return "invalid date"
    if not all(_finite(b[k]) and b[k] > 0 for k in PRICES):
        return "price not a positive finite number"
    o, h, l, c, v = (b[k] for k in ["open", "high", "low", "close", "volume"])
    if not (l <= min(o, c) and h >= max(o, c) and l <= h):
        return "inconsistent OHLC"
    if not _finite(v) or v < 0 or v != int(v):
        return "volume not a nonnegative integer"
    return None


def validate_bars(bars):
    """Return (valid rows as DataFrame sorted by date, list of {date, reason})."""
    issues, good = [], []
    for b in bars:
        reason = _row_issue(b)
        if reason:
            issues.append({"date": b.get("date") if isinstance(b, dict) else None, "reason": reason})
        else:
            good.append(b)
    # duplicate dates: reject every copy, even if only one copy is otherwise malformed;
    # we cannot tell which one is real
    counts = Counter(b["date"] for b in bars if isinstance(b, dict) and isinstance(b.get("date"), str))
    dups = {d for d, n in counts.items() if n > 1}
    issues += [{"date": d, "reason": "duplicate date"} for d in sorted(dups)]
    good = [b for b in good if b["date"] not in dups]
    df = pd.DataFrame(good, columns=REQUIRED).sort_values("date").reset_index(drop=True)
    df["volume"] = df["volume"].astype("int64")
    return df, issues


def canonical_sha256(bars):
    """Spec reference hash of the received snapshot; None if it cannot be serialized."""
    try:
        ordered = sorted(bars, key=lambda b: str(b.get("date")))  # stable for duplicates
        s = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, AttributeError):
        return None
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    bars = load_csv(sys.argv[1])
    df, issues = validate_bars(bars)
    print(json.dumps({"rows": len(bars), "valid_rows": len(df), "issues": issues,
                      "first_date": df["date"].iloc[0], "last_date": df["date"].iloc[-1],
                      "canonical_sha256": canonical_sha256(bars)}, indent=2))
