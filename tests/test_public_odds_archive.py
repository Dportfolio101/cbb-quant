import pandas as pd
import pytest

from src.public_odds_archive import load_public_odds_archive, load_public_team_aliases
from src.market_backtest import prepare_market_closes


def archive_rows():
    return pd.DataFrame([
        {
            "event_id": "event-1", "commence_time": "2025-11-02T00:00:00Z", "game_date": "2025-11-01",
            "home_team": "Alpha University Eagles", "away_team": "Beta College Bears",
            "home_team_canonical": "Alpha", "away_team_canonical": "Beta",
            "bookmaker": "book_a", "bookmaker_title": "Book A",
            "spread": -2.5, "total": 145.5, "timestamp": "2025-11-01T23:40:00Z",
            "moneyline_home_price": -130, "moneyline_away_price": 110,
        },
        {
            "event_id": "event-1", "commence_time": "2025-11-02T00:00:00Z", "game_date": "2025-11-01",
            "home_team_canonical": "Alpha", "away_team_canonical": "Beta",
            "bookmaker": "book_a", "bookmaker_title": "Book A",
            "spread": -3.0, "total": 146.0, "timestamp": "2025-11-01T23:55:00Z",
            "moneyline_home_price": -135, "moneyline_away_price": 115,
        },
        {
            "event_id": "event-1", "commence_time": "2025-11-01T19:00:00Z",
            "home_team_canonical": "Alpha", "away_team_canonical": "Beta",
            "bookmaker": "book_a", "bookmaker_title": "Book A",
            "spread": -4.0, "total": 147.0, "timestamp": "2025-11-02T00:05:00Z",
            "moneyline_home_price": -140, "moneyline_away_price": 120,
        },
        {
            "event_id": "event-1", "commence_time": "2025-11-02T00:00:00Z", "game_date": "2025-11-01",
            "home_team": "Alpha University Eagles", "away_team": "Beta College Bears",
            "home_team_canonical": "Alpha", "away_team_canonical": "Beta",
            "bookmaker": "book_b", "bookmaker_title": "Book B",
            "spread": -2.5, "total": 144.5, "timestamp": "2025-11-01T23:50:00Z",
            "moneyline_home_price": -125, "moneyline_away_price": 105,
        },
    ])


def test_public_archive_selects_latest_pregame_quote_per_book():
    rows = load_public_odds_archive(archive_rows())
    assert len(rows) == 2
    book_a = rows.set_index("provider").loc["Book A"]
    assert book_a.date == pd.Timestamp("2025-11-01")
    assert book_a.home_spread == pytest.approx(-3.0)
    assert book_a.total == pytest.approx(146.0)
    assert book_a.captured_at == pd.Timestamp("2025-11-01T23:55:00Z")
    assert set(rows.snapshot_type) == {"latest_pregame"}


def test_public_archive_aggregates_books_and_retains_provenance():
    rows = load_public_odds_archive(archive_rows())
    market = prepare_market_closes(rows)
    assert len(market) == 1
    assert market.iloc[0].home_spread == pytest.approx(-2.75)
    assert market.iloc[0].total == pytest.approx(145.25)
    assert market.iloc[0].provider_count == 2
    assert market.iloc[0].snapshot_type == "latest_pregame"
    assert market.iloc[0].market_source == "JDSB123/ncaam-historical-data"


def test_public_archive_rejects_post_tip_only_rows():
    rows = archive_rows().iloc[[2]].copy()
    with pytest.raises(ValueError, match="No valid pregame"):
        load_public_odds_archive(rows)


def test_public_archive_requires_timestamp_and_spread_total_schema():
    rows = archive_rows().drop(columns=["timestamp"])
    with pytest.raises(ValueError, match="timestamp"):
        load_public_odds_archive(rows)



def test_public_team_crosswalk_maps_espn_display_names_to_market_canonical():
    archive = pd.DataFrame([
        {
            "home_team": "Alpha University Eagles",
            "away_team": "Beta College Bears",
            "home_team_canonical": "Alpha",
            "away_team_canonical": "Beta",
        }
    ])
    source_aliases = {
        "alpha university eagles": "Alpha University",
        "beta college bears": "Beta College",
    }
    aliases = load_public_team_aliases(archive, source_aliases)
    assert aliases["alphauniversityeagles"] == "alpha"
    assert aliases["betacollegebears"] == "beta"


def test_market_comparison_uses_team_alias_crosswalk():
    from src.market_backtest import compare_to_closing_market

    market = load_public_odds_archive(archive_rows())
    forecasts = pd.DataFrame([{
        "date": pd.Timestamp("2025-11-01"),
        "home": "Alpha University Eagles",
        "away": "Beta College Bears",
        "home_win": 1.0,
        "home_win_prob": 0.60,
        "pred_margin": 4.0,
        "actual_margin": 5.0,
        "pred_total": 150.0,
        "actual_total": 148.0,
    }])
    aliases = {
        "alphauniversityeagles": "alpha",
        "betacollegebears": "beta",
    }
    matched, metrics = compare_to_closing_market(
        forecasts, market, team_aliases=aliases
    )
    assert len(matched) == 1
    assert metrics["matched_games"] == 1
