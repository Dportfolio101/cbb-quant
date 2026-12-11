"""Transparent opponent-adjusted efficiency baseline for NCAA men's basketball.

All ratings are calculated strictly from games before the requested cutoff.
The model is a research baseline; probabilities are not calibrated betting prices.
"""
import math
import numpy as np
import pandas as pd

HOME_COURT_POINTS = 3.0
MARGIN_SD_PROVISIONAL = 11.5
POSSESSION_MIN, POSSESSION_MAX = 45.0, 90.0

def _weighted_mean(values, weights, fallback):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    return float(np.average(values[mask], weights=weights[mask])) if mask.any() else float(fallback)

def _as_naive_timestamp(value):
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts

def ratings_as_of(games, as_of=None, half_life_days=45, prior_games=5):
    """Return team ratings using only games with date < as_of.

    Recent games receive exponential decay; early-season estimates shrink toward
    the current sample's league average with a five-game equivalent prior.
    """
    if games.empty:
        return pd.DataFrame()
    cutoff = _as_naive_timestamp(as_of) if as_of is not None else pd.Timestamp.utcnow().tz_localize(None)
    required = ["date", "team", "opponent", "points", "opp_points", "poss_est"]
    missing = set(required) - set(games.columns)
    if missing:
        raise ValueError("Missing model fields: " + ", ".join(sorted(missing)))
    data = games.loc[games["date"] < cutoff].dropna(subset=required).copy()
    data = data[data["poss_est"].between(POSSESSION_MIN, POSSESSION_MAX)]
    data = data[(data["points"] >= 0) & (data["opp_points"] >= 0)]
    if data.empty:
        return pd.DataFrame()
    data["team"] = data["team"].astype(str)
    data["opponent"] = data["opponent"].astype(str)
    age_days = (cutoff - data["date"]).dt.total_seconds().div(86400).clip(lower=0)
    data["weight"] = np.power(0.5, age_days / float(half_life_days))
    data["raw_off"] = 100.0 * data["points"] / data["poss_est"]
    data["raw_def"] = 100.0 * data["opp_points"] / data["poss_est"]
    league_off = _weighted_mean(data["raw_off"], data["weight"], 100.0)
    league_def = _weighted_mean(data["raw_def"], data["weight"], 100.0)
    teams = sorted(set(data["team"]) | set(data["opponent"]))
    off = {team: league_off for team in teams}
    deff = {team: league_def for team in teams}
    # Iterative opponent adjustment: offense is adjusted for opponents' defense,
    # defense for opponents' offense. Shrink low-sample teams toward league mean.
    for _ in range(20):
        next_off, next_def = {}, {}
        for team in teams:
            own = data[data["team"] == team]
            faced = data[data["opponent"] == team]
            if len(own):
                adj = own["raw_off"].to_numpy() - np.array([deff.get(x, league_def) - league_def for x in own["opponent"]])
                mean = _weighted_mean(adj, own["weight"], league_off)
                total_w = float(own["weight"].sum())
                next_off[team] = (mean * total_w + league_off * prior_games) / (total_w + prior_games)
            else:
                next_off[team] = league_off
            if len(faced):
                adj = faced["raw_def"].to_numpy() - np.array([off.get(x, league_off) - league_off for x in faced["team"]])
                mean = _weighted_mean(adj, faced["weight"], league_def)
                total_w = float(faced["weight"].sum())
                next_def[team] = (mean * total_w + league_def * prior_games) / (total_w + prior_games)
            else:
                next_def[team] = league_def
        off, deff = next_off, next_def
    pace_by_team = data.groupby("team").apply(lambda x: _weighted_mean(x["poss_est"], x["weight"], data["poss_est"].mean()), include_groups=False).to_dict()
    count_by_team = data.groupby("team").size().to_dict()
    weight_by_team = data.groupby("team")["weight"].sum().to_dict()
    return pd.DataFrame([{
        "team": team, "off_adj": off[team], "def_adj": deff[team],
        "pace": float(pace_by_team.get(team, data["poss_est"].mean())),
        "games": int(count_by_team.get(team, 0)),
        "effective_games": float(weight_by_team.get(team, 0.0)),
    } for team in teams])

def predict_matchup(ratings, away, home, neutral=False, home_court_points=HOME_COURT_POINTS, margin_sd=MARGIN_SD_PROVISIONAL):
    if ratings.empty:
        raise ValueError("No historical games available before the prediction date.")
    indexed = ratings.set_index("team")
    if away not in indexed.index or home not in indexed.index:
        raise ValueError("One or both teams do not have pregame ratings.")
    away_rating, home_rating = indexed.loc[away], indexed.loc[home]
    possessions = float(np.clip((away_rating["pace"] + home_rating["pace"]) / 2, 55, 82))
    league_eff = float((ratings["off_adj"].mean() + ratings["def_adj"].mean()) / 2)
    away_eff = float(np.clip(away_rating["off_adj"] + home_rating["def_adj"] - league_eff, 80, 135))
    home_eff = float(np.clip(home_rating["off_adj"] + away_rating["def_adj"] - league_eff, 80, 135))
    away_points = possessions * away_eff / 100
    home_points = possessions * home_eff / 100 + (0.0 if neutral else float(home_court_points))
    margin = home_points - away_points
    z = margin / (float(margin_sd) * math.sqrt(2))
    home_probability = 0.5 * (1.0 + math.erf(z))
    return {
        "away_points": float(away_points), "home_points": float(home_points),
        "total": float(away_points + home_points), "home_margin": float(margin),
        "home_spread": float(-margin), "home_win_prob": float(home_probability),
        "away_win_prob": float(1.0 - home_probability), "possessions": possessions,
        "away_games": int(away_rating["games"]), "home_games": int(home_rating["games"]),
        "home_court_points": 0.0 if neutral else float(home_court_points),
        "probability_status": "PROVISIONAL - not calibrated",
    }
