import pandas as pd
import pytest

from src.public_odds_archive import load_public_odds_archive
from src.market_backtest import prepare_market_closes


def archive_rows():
    return pd.DataFrame([
        {
            "event_id": "event-1", "commence_time": "2025-11-01T19:00:00Z",
            "home_team_canonical": "Alpha", "away_team_canonical": "Beta",
            "bookmaker": "book_a", "bookmaker_title": "Book A",
            "spread": -2.5, "total": 145.5, "timestamp": "2025-11-01T18:40:00Z",
            "moneyline_home_price": -130, "moneyline_away_price": 110,
        },
        {
            "event_id": "event-1", "commence_time": "2025-11-01T19:00:00Z",
            "home_team_canonical": "Alpha", "away_team_canonical": "Beta",
            "bookmaker": "book_a", "bookmaker_title": "Book A",
            "spread": -3.0, "total": 146.0, "timestamp": "2025-11-01T18:55:00Z",
            "moneyline_home_price": -135, "moneyline_away_price": 115,
        },
        {
            "event_id": "event-1", "commence_time": "2025-11-01T19:00:00Z",
            "home_team_canonical": "Alpha", "away_team_canonical": "Beta",
            "bookmaker": "book_a", "bookmaker_title": "Book A",
            "spread": -4.0, "total": 147.0, "timestamp": "2025-11-01T19:05:00Z",
            "moneyline_home_price": -140, "moneyline_away_price": 120,
        },
        {
            "event_id": "event-1", "commence_time": "2025-11-01T19:00:00Z",
            "home_team_canonical": "Alpha", "away_team_canonical": "Beta",
            "bookmaker": "book_b", "bookmaker_title": "Book B",
            "spread": -2.5, "total": 144.5, "timestamp": "2025-11-01T18:50:00Z",
            "moneyline_home_price": -125, "moneyline_away_price": 105,
        },
    ])


def test_public_archive_selects_latest_pregame_quote_per_book():
    rows = load_public_odds_archive(archive_rows())
    assert len(rows) == 2
    book_a = rows.set_index("provider").loc["Book A"]
    assert book_a.home_spread == pytest.approx(-3.0)
    assert book_a.total == pytest.approx(146.0)
    assert book_a.captured_at == pd.Timestamp("2025-11-01T18:55:00Z")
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
