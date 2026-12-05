import pytest

from src.config import ConfigError, load_config

BASE = {"ROLL_NO": "23I-0537"}


def test_offline_starts_without_credentials():
    cfg = load_config(BASE)
    assert not cfg.replay and cfg.roll_no == "23I-0537" and cfg.bars_limit == 750 and cfg.poll_seconds == 5


def test_roll_no_keeps_leading_zeros():
    assert load_config({"ROLL_NO": "0042"}).roll_no == "0042"


def test_replay_rejects_missing_credentials_clearly():
    with pytest.raises(ConfigError, match="MARKET_API_URL, MARKET_API_TOKEN, SESSION_ID"):
        load_config({**BASE, "DATA_MODE": "replay"})


@pytest.mark.parametrize("env", [{}, {**BASE, "BARS_LIMIT": "0"}, {**BASE, "BARS_LIMIT": "1501"},
                                 {**BASE, "POLL_SECONDS": "-1"}, {**BASE, "DATA_MODE": "live"},
                                 {**BASE, "DATA_MODE": "replay", "MARKET_API_URL": "https://x/v1",
                                  "MARKET_API_TOKEN": "t", "SESSION_ID": "s"}])
def test_invalid_config_rejected(env):
    with pytest.raises(ConfigError):
        load_config(env)


def test_replay_ok_strips_trailing_slash():
    cfg = load_config({**BASE, "DATA_MODE": "replay", "MARKET_API_URL": "https://x.example/",
                       "MARKET_API_TOKEN": "t", "SESSION_ID": "s"})
    assert cfg.replay and cfg.market_api_url == "https://x.example"


def test_unset_mode_with_replay_credentials_means_replay():
    creds = {"MARKET_API_URL": "https://x.example", "MARKET_API_TOKEN": "t", "SESSION_ID": "s"}
    assert load_config({**BASE, **creds}).replay  # instructor .env may carry only these four keys
    assert not load_config({**BASE, **creds, "DATA_MODE": "offline"}).replay  # explicit mode wins
    assert not load_config({**BASE, "MARKET_API_URL": "https://x.example"}).replay
