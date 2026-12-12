import pandas as pd
import pytest

from src.cbbd_lines import normalize_cbbd_lines


def sample():
    return [{
        "gameId": 123,
        "season": 2026,
        "seasonType": "regular",
        "startDate": "2025-12-10T01:00:00Z",
        "homeTeam": "Home University",
        "awayTeam": "Away College",
        "homeScore": 75,
        "awayScore": 70,
        "lines": [
            {
                "provider": "Book A",
                "spread": -4.5,
                "overUnder": 145.5,
                "homeMoneyline": -200,
                "awayMoneyline": 170,
                "spreadOpen": -3.5,
                "overUnderOpen": 147.5,
            }
        ],
    }]


def test_normalize_cbbd_lines_keeps_provider_and_opening_fields():
    frame = normalize_cbbd_lines(sample())
    assert len(frame) == 1
    assert frame.loc[0, "home_spread"] == pytest.approx(-4.5)
    assert frame.loc[0, "total"] == pytest.approx(145.5)
    assert frame.loc[0, "home_moneyline"] == -200
    assert frame.loc[0, "spread_open"] == pytest.approx(-3.5)
    assert frame.loc[0, "snapshot_type"] == "latest_recorded"
    assert frame.loc[0, "market_source"] == "CBBD"
    assert pd.isna(frame.loc[0, "captured_at"]) if "captured_at" in frame else True


def test_normalize_cbbd_can_flip_spread_sign():
    frame = normalize_cbbd_lines(sample(), spread_sign="away")
    assert frame.loc[0, "home_spread"] == pytest.approx(4.5)


def test_normalize_cbbd_excludes_upcoming_and_missing_lines():
    payload = sample()
    payload.append({
        "gameId": 124, "startDate": "2026-12-12T01:00:00Z",
        "homeTeam": "A", "awayTeam": "B", "homeScore": None,
        "awayScore": None, "lines": payload[0]["lines"]
    })
    payload[0]["lines"].append({
        "provider": "Book B", "spread": None, "overUnder": 150
    })
    frame = normalize_cbbd_lines(payload)
    assert len(frame) == 1
    assert frame.loc[0, "cbbd_game_id"] == "123"


def test_normalize_cbbd_rejects_unknown_spread_sign():
    with pytest.raises(ValueError, match="spread_sign"):
        normalize_cbbd_lines(sample(), spread_sign="unknown")
