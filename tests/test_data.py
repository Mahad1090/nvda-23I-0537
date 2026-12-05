import hashlib
from pathlib import Path

import pytest

from src.data import canonical_sha256, load_csv, validate_bars

CLEAN = [
    {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000},
    {"date": "2025-03-07", "open": 123.0, "high": 126.0, "low": 122.0, "close": 125.0, "volume": 230000000},
    {"date": "2025-03-10", "open": 125.0, "high": 126.0, "low": 120.0, "close": 121.0, "volume": 250000000},
]


def with_change(i, **kw):
    bars = [dict(b) for b in CLEAN]
    bars[i].update(kw)
    return bars


def test_clean_bars_pass():
    df, issues = validate_bars(CLEAN)
    assert issues == [] and len(df) == 3


@pytest.mark.parametrize("bars", [
    with_change(1, close=None),
    with_change(1, volume=-5),
    with_change(1, volume=1.5),
    with_change(1, high=124.0),          # high < close
    with_change(1, date="2025-02-30"),
    with_change(1, open=float("nan")),
    with_change(1, low=True),
    [CLEAN[0], {k: v for k, v in CLEAN[1].items() if k != "close"}],
])
def test_malformed_row_rejected(bars):
    df, issues = validate_bars(bars)
    assert len(issues) == 1 and "2025-03-07" not in set(df["date"])


def test_duplicate_date_rejects_all_copies():
    df, issues = validate_bars(CLEAN + [dict(CLEAN[1], close=124.0)])
    assert list(df["date"]) == ["2025-03-06", "2025-03-10"]
    assert issues == [{"date": "2025-03-07", "reason": "duplicate date"}]


def test_duplicate_date_with_one_malformed_copy_rejects_both():
    df, issues = validate_bars(CLEAN + [dict(CLEAN[1], close=None)])
    assert list(df["date"]) == ["2025-03-06", "2025-03-10"]
    assert {"date": "2025-03-07", "reason": "duplicate date"} in issues


def test_output_sorted_and_extra_keys_ignored():
    df, issues = validate_bars([dict(b, extra=1) for b in reversed(CLEAN)])
    assert not issues and list(df["date"]) == sorted(df["date"]) and list(df.columns)[-1] == "volume"


def test_canonical_hash_matches_spec_reference():
    expected = hashlib.sha256(
        b'[{"close":10.0,"date":"2025-01-01","high":11.0,"low":9.0,"open":10.0,"volume":5}]').hexdigest()
    bar = {"volume": 5, "open": 10.0, "low": 9.0, "high": 11.0, "date": "2025-01-01", "close": 10.0}
    assert canonical_sha256([bar]) == expected
    assert canonical_sha256(CLEAN) == canonical_sha256(list(reversed(CLEAN)))
    assert canonical_sha256(with_change(0, close=float("nan"))) is None


def test_development_csv_is_clean():
    path = Path(__file__).resolve().parents[1] / "data" / "nvda.csv"
    if not path.exists():
        pytest.skip("data/nvda.csv not pulled (run dvc pull)")
    df, issues = validate_bars(load_csv(path))
    assert issues == [] and len(df) > 1000
