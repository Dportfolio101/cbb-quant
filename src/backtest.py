"""Chronological game-level backtesting with strict pregame information cutoffs."""
import numpy as np
import pandas as pd
from .model import ratings_as_of, predict_matchup

def build_game_table(team_games):
    required = {"game_id", "date", "team", "opponent", "points", "opp_points", "poss_est", "is_home", "is_away"}
    missing = required - set(team_games.columns)
    if missing:
        raise ValueError("Backtest requires: " + ", ".join(sorted(missing)))
    rows = []
    data = team_games.dropna(subset=["game_id", "date", "team", "opponent", "points", "opp_points", "poss_est"])
    for game_id, group in data.groupby("game_id", sort=False):
        home, away = group[group["is_home"]], group[group["is_away"]]
        if len(home) != 1 or len(away) != 1:
            continue
        h, a = home.iloc[0], away.iloc[0]
        if str(h["team"]) != str(a["opponent"]) or str(a["team"]) != str(h["opponent"]):
            if "team_id" not in group or "opponent_id" not in group:
                continue
            if h["team_id"] != a["opponent_id"] or a["team_id"] != h["opponent_id"]:
                continue
        neutral = h.get("neutral_site", pd.NA)
        if pd.isna(neutral):
            continue  # do not invent home-court status when schedule metadata is missing
        rows.append({
            "game_id": game_id, "date": min(h["date"], a["date"]),
            "home": str(h["team"]), "away": str(a["team"]),
            "home_points": float(h["points"]), "away_points": float(a["points"]),
            "neutral": bool(neutral),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["date", "game_id"]).reset_index(drop=True)

def walk_forward_backtest(team_games, min_team_games=3, max_games=1500):
    """Forecast each game using ratings built only from earlier calendar dates.

    For runtime, optional max_games limits the evaluated tail; historical training
    data remains available to each forecast. Games on the same date are all held out.
    """
    game_table = build_game_table(team_games)
    if game_table.empty:
        return pd.DataFrame(), {"error": "No paired games with schedule neutral-site metadata. Download schedule files as well as team-box files."}
    if max_games:
        game_table = game_table.tail(int(max_games)).copy()
    forecasts = []
    for date, slate in game_table.groupby("date", sort=True):
        ratings = ratings_as_of(team_games, date)
        if ratings.empty:
            continue
        eligible = set(ratings.loc[ratings["games"] >= min_team_games, "team"])
        for game in slate.itertuples(index=False):
            if game.home not in eligible or game.away not in eligible:
                continue
            try:
                pred = predict_matchup(ratings, game.away, game.home, neutral=game.neutral)
            except (ValueError, KeyError):
                continue
            actual_margin = game.home_points - game.away_points
            actual_total = game.home_points + game.away_points
            forecasts.append({
                "game_id": game.game_id, "date": date, "home": game.home, "away": game.away,
                "neutral": game.neutral, "actual_home": game.home_points, "actual_away": game.away_points,
                "pred_home": pred["home_points"], "pred_away": pred["away_points"],
                "pred_margin": pred["home_margin"], "actual_margin": actual_margin,
                "pred_total": pred["total"], "actual_total": actual_total,
                "home_win_prob": pred["home_win_prob"], "home_win": int(actual_margin > 0),
                "margin_error": pred["home_margin"] - actual_margin,
                "total_error": pred["total"] - actual_total,
            })
    result = pd.DataFrame(forecasts)
    if result.empty:
        return result, {"error": "No games met the minimum pregame sample requirement."}
    margin_error, total_error = result["margin_error"].to_numpy(), result["total_error"].to_numpy()
    p = np.clip(result["home_win_prob"].to_numpy(), 1e-6, 1 - 1e-6)
    y = result["home_win"].to_numpy()
    metrics = {
        "games": int(len(result)), "date_start": str(result["date"].min().date()),
        "date_end": str(result["date"].max().date()),
        "spread_mae": float(np.mean(np.abs(margin_error))),
        "spread_rmse": float(np.sqrt(np.mean(margin_error ** 2))),
        "total_mae": float(np.mean(np.abs(total_error))),
        "total_rmse": float(np.sqrt(np.mean(total_error ** 2))),
        "home_win_brier": float(np.mean((p-y) ** 2)),
        "home_win_log_loss": float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),
        "home_win_accuracy": float(np.mean((p >= 0.5) == y)),
        "note": "Out-of-sample chronological diagnostics only. Fixed margin SD is provisional; this is not ROI or proof of a betting edge.",
    }
    return result, metrics
