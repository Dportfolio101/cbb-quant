import pandas as pd
import pytest

from src.dunkapi import API_URL, normalize_dunkapi_payload


def sample_payload():
    return {
        "data": {
            "games": [{
                "game_id": "401921099",
                "date": "2026-12-04",
                "home": {"name": "Rice"},
                "away": {"name": "Sam Houston"},
                "books": [
                    {
                        "provider": "Book A",
                        "home_ml_close": -105,
                        "away_ml_close": -115,
                        "home_spread_close": 1.5,
                        "total_close": 156.5,
                        "captured_at": "2026-12-04T23:30:00Z",
                    },
                    {
                        "provider": "Book B",
                        "home_ml_close": -103,
                        "away_ml_close": -117,
                        "home_spread_close": 1.0,
                        "total_close": 157.5,
                        "captured_at": "2026-12-04T23:31:00Z",
                    },
                ],
            }]
        }
    }


def test_ncaam_client_uses_documented_college_route():
    assert API_URL == "https://mcp.dunkapi.com/v1/ncaam/get_odds"


def test_normalize_dunkapi_closing_rows_to_existing_import_schema():
    games, odds = normalize_dunkapi_payload(sample_payload())
    assert len(games) == 1
    assert len(odds) == 2
    assert set(odds.snapshot_type) == {"closing"}
    assert set(odds.game_id) == {"401921099"}
    assert odds.loc[0, "spread_home"] == pytest.approx(1.5)
    assert odds.loc[0, "total"] == pytest.approx(156.5)
    assert odds.loc[0, "ml_home"] == -105
    assert pd.notna(odds.loc[0, "captured_at"])


def test_normalize_unwrapped_empty_day_response():
    games, odds = normalize_dunkapi_payload({"games": []})
    assert games.empty and odds.empty


def test_normalize_drops_incomplete_games_and_lines():
    payload = sample_payload()
    payload["data"]["games"][0]["books"].append({
        "provider": "Book C", "home_spread_close": None, "total_close": 150
    })
    games, odds = normalize_dunkapi_payload(payload)
    assert len(games) == 1
    assert len(odds) == 2


def test_normalize_requires_games_array():
    with pytest.raises(ValueError, match="games"):
        normalize_dunkapi_payload({"data": {}})


def test_dunkapi_csv_schema_flows_through_existing_market_importer():
    from src.market_backtest import load_sportsdatahq_closes, prepare_market_closes

    games, odds = normalize_dunkapi_payload(sample_payload())
    closes = load_sportsdatahq_closes(games, odds)
    market = prepare_market_closes(closes)

    assert len(closes) == 2
    assert len(market) == 1
    assert market.loc[0, "provider_count"] == 2
    assert market.loc[0, "home_spread"] == pytest.approx(1.25)
    assert market.loc[0, "total"] == pytest.approx(157.0)
    assert market.loc[0, "captured_at"] == pd.Timestamp("2026-12-04T23:31:00Z")


def test_date_file_preserves_date_only_values_and_converts_timestamps_to_eastern(tmp_path):
    from scripts.fetch_dunkapi_odds import _read_dates

    source = tmp_path / "schedule.csv"
    pd.DataFrame({
        "date": ["2025-11-02", "2025-11-02T01:00:00Z", "2025-11-02T17:00:00Z"]
    }).to_csv(source, index=False)

    assert _read_dates(str(source)) == ["2025-11-01", "2025-11-02"]
