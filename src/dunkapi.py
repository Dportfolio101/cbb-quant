"""DunkAPI NCAAM odds client and normalization helpers.

The API returns one game object with a books[] list. We normalize each
book's closing prices into the SportsDataHQ-compatible CSV schema already
consumed by src.market_backtest.load_sportsdatahq_closes.
"""
from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

# DunkAPI documents a dedicated NCAAM REST route. Do not silently rely on
# the generic NBA-default route when requesting college basketball.
API_URL = "https://mcp.dunkapi.com/v1/ncaam/get_odds"
GAME_COLUMNS = ["game_id", "date", "home", "away"]
ODDS_COLUMNS = [
    "game_id", "bookmaker", "snapshot_type", "captured_at",
    "ml_home", "ml_away", "spread_home", "total",
]


def _unwrap_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Accept both REST's {data: ...} wrapper and an unwrapped payload."""
    if not isinstance(payload, dict):
        raise ValueError("DunkAPI response must be a JSON object.")
    data = payload.get("data", payload)
    if not isinstance(data, dict):
        raise ValueError("DunkAPI response 'data' field must be an object.")
    return data


def normalize_dunkapi_payload(payload: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert a get_odds response into games and per-book closing tables."""
    data = _unwrap_payload(payload)
    games = data.get("games")
    if not isinstance(games, list):
        raise ValueError("DunkAPI response is missing a games[] list.")

    game_rows: list[dict[str, Any]] = []
    odds_rows: list[dict[str, Any]] = []
    for game in games:
        if not isinstance(game, dict):
            continue
        game_id = game.get("game_id")
        game_date = game.get("date")
        home = game.get("home") or {}
        away = game.get("away") or {}
        home_name = home.get("name") if isinstance(home, dict) else home
        away_name = away.get("name") if isinstance(away, dict) else away
        if game_id is None or not game_date or not home_name or not away_name:
            continue

        game_rows.append({
            "game_id": str(game_id),
            "date": str(game_date),
            "home": str(home_name),
            "away": str(away_name),
        })

        books = game.get("books") or []
        if not isinstance(books, list):
            continue
        for book in books:
            if not isinstance(book, dict):
                continue
            spread = book.get("home_spread_close")
            total = book.get("total_close")
            # Spread and total are required for the model's market benchmark.
            if spread is None or total is None:
                continue
            odds_rows.append({
                "game_id": str(game_id),
                "bookmaker": book.get("provider") or book.get("bookmaker") or "unknown",
                "snapshot_type": "closing",
                "captured_at": book.get("captured_at"),
                "ml_home": book.get("home_ml_close"),
                "ml_away": book.get("away_ml_close"),
                "spread_home": spread,
                "total": total,
            })

    games_frame = pd.DataFrame(game_rows, columns=GAME_COLUMNS)
    odds_frame = pd.DataFrame(odds_rows, columns=ODDS_COLUMNS)
    if not game_rows:
        return games_frame, odds_frame
    games_frame = games_frame.drop_duplicates(subset=["game_id"], keep="last")
    return games_frame, odds_frame


def fetch_dunkapi_day(session, api_key: str, day: str, timeout: int = 30) -> dict[str, Any]:
    """Fetch one US-Eastern slate. A daily request is documented as 10 credits."""
    if not api_key or not api_key.strip():
        raise ValueError("A DunkAPI key is required; set DUNKAPI_API_KEY.")
    # Validate date before sending a billable request.
    date.fromisoformat(day)
    response = session.post(
        API_URL,
        json={"league": "ncaam", "date": day},
        headers={"Content-Type": "application/json", "x-api-key": api_key},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    # Fail closed on API error payloads rather than writing partial/corrupt data.
    if isinstance(payload, dict) and payload.get("error"):
        raise RuntimeError(f"DunkAPI error for {day}: {payload['error']}")
    _unwrap_payload(payload)
    return payload
