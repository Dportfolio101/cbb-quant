"""Normalize historical provider lines from CollegeBasketballData.com (CBBD).

CBBD's documented schema does not include a quote timestamp or an explicit
closing flag. The non-opening spread/total are therefore labelled
latest_recorded, never verified closing.
"""
from __future__ import annotations

import pandas as pd

OUTPUT_COLUMNS = [
    "date", "home", "away", "home_spread", "total",
    "home_moneyline", "away_moneyline", "provider",
    "spread_open", "total_open", "snapshot_type", "market_source",
    "cbbd_game_id", "season_type",
]


def normalize_cbbd_lines(payload, spread_sign: str = "home") -> pd.DataFrame:
    """Flatten CBBD /lines responses to one row per game/provider.

    spread_sign='home' treats the API's spread as the home-team handicap;
    'away' negates it. Verify this convention against a known game before
    using the resulting CSV for model evaluation.
    """
    if spread_sign not in {"home", "away"}:
        raise ValueError("spread_sign must be 'home' or 'away'.")
    data = payload.get("data", payload) if isinstance(payload, dict) else payload
    if not isinstance(data, list):
        raise ValueError("CBBD /lines response must be a JSON array.")
    rows = []
    for game in data:
        if not isinstance(game, dict):
            continue
        game_id = game.get("gameId")
        start = game.get("startDate")
        home = game.get("homeTeam")
        away = game.get("awayTeam")
        # Use completed games only; upcoming events have no final scores.
        if game_id is None or not start or not home or not away:
            continue
        if game.get("homeScore") is None or game.get("awayScore") is None:
            continue
        lines = game.get("lines") or []
        if not isinstance(lines, list):
            continue
        for line in lines:
            if not isinstance(line, dict):
                continue
            spread = pd.to_numeric(line.get("spread"), errors="coerce")
            total = pd.to_numeric(line.get("overUnder"), errors="coerce")
            if pd.isna(spread) or pd.isna(total):
                continue
            if spread_sign == "away":
                spread = -float(spread)
            rows.append({
                "date": start,
                "home": str(home),
                "away": str(away),
                "home_spread": float(spread),
                "total": float(total),
                "home_moneyline": pd.to_numeric(line.get("homeMoneyline"), errors="coerce"),
                "away_moneyline": pd.to_numeric(line.get("awayMoneyline"), errors="coerce"),
                "provider": str(line.get("provider") or "unknown"),
                "spread_open": pd.to_numeric(line.get("spreadOpen"), errors="coerce"),
                "total_open": pd.to_numeric(line.get("overUnderOpen"), errors="coerce"),
                "snapshot_type": "latest_recorded",
                "market_source": "CBBD",
                "cbbd_game_id": str(game_id),
                "season_type": game.get("seasonType"),
            })
    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if result.empty:
        return result
    result["date"] = pd.to_datetime(result["date"], utc=True, errors="coerce").dt.tz_convert(None).dt.normalize()
    result = result.dropna(subset=["date", "home_spread", "total"])
    result = result.drop_duplicates(["cbbd_game_id", "provider"], keep="last")
    return result.reset_index(drop=True)
