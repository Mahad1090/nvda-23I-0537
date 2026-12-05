"""Prediction envelope contract, tested on Agent.decide() directly (no HTTP)."""
import json

import numpy as np
import pytest

from src.agent import Agent
from src.config import load_config
from src.mock_server import ABSTAIN_CODES, PRED_KEYS
from tests.test_agent import native_bars

META = {"version": "stub-v1", "sha256": "0" * 64, "trained_through": "2000-01-03"}


class Stub:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.array([[1 - self.p, self.p]] * len(X))


@pytest.fixture
def agent(tmp_path):
    cfg = load_config({"ROLL_NO": "23I-0537", "EVIDENCE_PATH": str(tmp_path / "ev"),
                       "MODEL_DIR": str(tmp_path / "m")})
    return Agent(cfg)


def decide(agent, p=0.6, bars=None):
    agent.serving = (Stub(p), META)
    bars = bars if bars is not None else native_bars(120)
    s = {"session_id": "s1", "event_id": "evt-0001", "as_of": bars[-1]["date"] if bars else None,
         "next_session": "2099-01-01"}
    history = {}
    payload, ctx = agent.decide(s, bars, history)
    return payload, ctx, history


def test_predicted_envelope_matches_contract(agent):
    p, _, _ = decide(agent, 0.63)
    assert set(p) == PRED_KEYS
    assert p["schema_version"] == "1.0" and p["symbol"] == "NVDA" and p["roll_no"] == "23I-0537"
    assert p["status"] == "PREDICTED" and p["reason_code"] == "OK" and p["direction"] == "UP"
    assert isinstance(p["probability_up"], float) and 0 <= p["probability_up"] <= 1
    assert isinstance(p["drift_detected"], bool)
    assert len(p["data_sha256"]) == 64 and p["data_sha256"] == p["data_sha256"].lower()
    assert p["model_version"] == "stub-v1" and p["trained_through"] <= p["as_of"]
    json.dumps(p, allow_nan=False)  # strict JSON


@pytest.mark.parametrize("prob,direction", [(0.5, "DOWN"), (0.5000004, "DOWN"), (0.500001, "UP"),
                                            (0.0, "DOWN"), (1.0, "UP"), (0.3, "DOWN")])
def test_direction_follows_submitted_probability(agent, prob, direction):
    p, _, _ = decide(agent, prob)
    assert p["direction"] == direction
    assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")  # rule holds on the sent value


@pytest.mark.parametrize("prob", [float("nan"), 1.2, -0.1])
def test_invalid_model_output_abstains(agent, prob):
    p, _, _ = decide(agent, prob)
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "MODEL_UNAVAILABLE"
    json.dumps(p, allow_nan=False)


def test_abstained_envelope_matches_contract(agent):
    bars = native_bars(120)
    bars[-1]["close"] = None
    p, _, _ = decide(agent, 0.6, bars)
    assert set(p) == PRED_KEYS and p["status"] == "ABSTAINED"
    assert p["direction"] is None and p["probability_up"] is None and p["reason_code"] in ABSTAIN_CODES
    assert isinstance(p["drift_detected"], bool)


def test_nan_in_snapshot_gives_null_hash_and_invalid_data(agent):
    bars = native_bars(120)
    bars[50]["close"] = float("nan")  # an earlier bar: the snapshot cannot be canonically serialised
    p, _, _ = decide(agent, 0.6, bars)
    assert p["data_sha256"] is None and p["reason_code"] == "INVALID_DATA"


def test_duplicate_as_of_abstains(agent):
    bars = native_bars(120)
    bars.append({**bars[-1], "close": bars[-1]["close"] * 1.01})
    p, _, _ = decide(agent, 0.6, bars)
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA"


def test_duplicate_earlier_date_still_predicts_with_unique_history(agent):
    bars = native_bars(120)
    dup = bars[50]["date"]
    bars.insert(51, {**bars[50], **{k: bars[50][k] * 1.02 for k in ("open", "high", "low", "close")}})
    p, ctx, history = decide(agent, 0.6, bars)
    assert p["status"] == "PREDICTED" and ctx["issues"] == [{"date": dup, "reason": "duplicate date"}]
    assert dup not in history and len(history) == 119  # both conflicting copies rejected, never fabricated


def test_insufficient_history_abstains(agent):
    p, _, _ = decide(agent, 0.6, native_bars(40))
    assert p["reason_code"] == "INSUFFICIENT_DATA"


def test_serving_model_trained_past_as_of_is_not_used(agent):
    # serving claims data through 2099: must fall back to the newest shipped model trained before as_of
    agent.serving = (Stub(0.9), {**META, "trained_through": "2099-01-01"})
    bars = native_bars(120)
    s = {"session_id": "s1", "event_id": "evt-0001", "as_of": bars[-1]["date"], "next_session": "2099-01-01"}
    p, _ = agent.decide(s, bars, {})
    assert p["status"] == "PREDICTED" and p["model_version"] != "stub-v1"
    assert p["trained_through"] <= p["as_of"]
