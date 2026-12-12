"""Opponent-adjusted team strength and a pregame-only four-factor matchup layer."""
import math
import numpy as np
import pandas as pd

HOME_COURT_POINTS = 3.0
MARGIN_SD_PROVISIONAL = 11.5
FOUR_FACTOR_BLEND = 0.25
FOUR_FACTOR_RIDGE = 8.0
FACTOR_NAMES = ("efg_pct", "tov_pct", "orb_pct", "ft_rate")


def _cutoff(value):
    ts = pd.Timestamp(value)
    return ts.tz_convert(None) if ts.tzinfo is not None else ts


def _weighted_ratio(numerator, denominator, weights, groups, teams):
    n = (numerator * weights).groupby(groups).sum(min_count=1).reindex(teams)
    den = (denominator * weights).groupby(groups).sum(min_count=1).reindex(teams)
    return n / den.replace(0, np.nan)


def _apply_venue_adjustment(games, venue_adjustment_points):
    """Return a copy with a fixed home-court margin removed from known non-neutral games."""
    d = games.copy()
    if venue_adjustment_points < 0:
        raise ValueError("venue_adjustment_points cannot be negative.")
    if venue_adjustment_points and {"neutral_site", "is_home", "is_away"}.issubset(d.columns):
        d["points"] = d["points"].astype(float)
        d["opp_points"] = d["opp_points"].astype(float)
        known_venue = d.neutral_site.notna() & d.is_home.notna() & d.is_away.notna()
        non_neutral = known_venue & ~d.neutral_site.fillna(True).astype(bool)
        side = d.is_home.astype(bool).astype(float) - d.is_away.astype(bool).astype(float)
        adjustment = side * float(venue_adjustment_points) / 2.0
        d.loc[non_neutral, "points"] = d.loc[non_neutral, "points"] - adjustment.loc[non_neutral]
        d.loc[non_neutral, "opp_points"] = d.loc[non_neutral, "opp_points"] + adjustment.loc[non_neutral]
    return d


def ratings_as_of(games, as_of=None, half_life_days=45, prior_games=5, venue_adjustment_points=0.0):
    """Build ratings using games strictly before as_of; all factor rates are weighted."""
    if games.empty:
        return pd.DataFrame()
    if half_life_days <= 0 or prior_games < 0:
        raise ValueError("Invalid decay or prior.")
    cutoff = _cutoff(as_of) if as_of is not None else pd.Timestamp.utcnow().tz_localize(None)
    required = ["date", "team", "opponent", "points", "opp_points", "poss_est"]
    missing = set(required) - set(games.columns)
    if missing:
        raise ValueError("Missing model fields: " + ", ".join(sorted(missing)))
    d = games.loc[games.date < cutoff].dropna(subset=required).copy()
    d = d[d.poss_est.between(45, 90) & (d.points >= 0) & (d.opp_points >= 0)]
    if d.empty:
        return pd.DataFrame()
    d["team"] = d.team.astype(str)
    d["opponent"] = d.opponent.astype(str)
    age = (cutoff - d.date).dt.total_seconds().div(86400).clip(lower=0)
    d["weight"] = np.power(0.5, age / float(half_life_days))
    d = _apply_venue_adjustment(d, venue_adjustment_points)
    d["raw_off"] = 100 * d.points / d.poss_est
    d["raw_def"] = 100 * d.opp_points / d.poss_est
    total = d.weight.sum()
    league_off = float((d.raw_off * d.weight).sum() / total)
    league_def = float((d.raw_def * d.weight).sum() / total)
    teams = sorted(set(d.team) | set(d.opponent))
    off = pd.Series(league_off, index=teams, dtype=float)
    deff = pd.Series(league_def, index=teams, dtype=float)
    for _ in range(20):
        adj = d.raw_off - (d.opponent.map(deff).fillna(league_def).to_numpy() - league_def)
        num = (pd.Series(adj, index=d.index) * d.weight).groupby(d.team).sum()
        den = d.groupby("team").weight.sum()
        no = (num + league_off * prior_games) / (den + prior_games)
        adjd = d.raw_def - (d.opponent.map(off).fillna(league_off).to_numpy() - league_off)
        numd = (pd.Series(adjd, index=d.index) * d.weight).groupby(d.team).sum()
        nd = (numd + league_def * prior_games) / (den + prior_games)
        off = no.reindex(teams).fillna(league_off)
        deff = nd.reindex(teams).fillna(league_def)

    pn = (d.poss_est * d.weight).groupby(d.team).sum()
    pdn = d.groupby("team").weight.sum()
    pace = (pn / pdn).reindex(teams).fillna(d.poss_est.mean())
    counts = d.groupby("team").size().reindex(teams).fillna(0)
    effective = d.groupby("team").weight.sum().reindex(teams).fillna(0)

    # Team offensive four factors.
    factors = {}
    if {"fgm", "fg3m", "fga"}.issubset(d.columns):
        factors["efg_pct"] = _weighted_ratio(d.fgm + 0.5 * d.fg3m, d.fga, d.weight, d.team, teams)
    if "tov" in d.columns:
        factors["tov_pct"] = _weighted_ratio(d.tov, d.poss_est, d.weight, d.team, teams)
    if {"orb", "dreb", "game_id"}.issubset(d.columns):
        opp_dreb = d.set_index(["game_id", "team"]).dreb
        keys = pd.MultiIndex.from_arrays([d.game_id, d.opponent])
        allowed_dreb = opp_dreb.reindex(keys).to_numpy()
        factors["orb_pct"] = _weighted_ratio(d.orb, d.orb + pd.Series(allowed_dreb, index=d.index), d.weight, d.team, teams)
    if {"fta", "fga"}.issubset(d.columns):
        factors["ft_rate"] = _weighted_ratio(d.fta, d.fga, d.weight, d.team, teams)

    # Defensive four-factor profile: opponents' offensive rates in games against this team.
    for name, values in list(factors.items()):
        opponent_values = values.reindex(d.opponent).to_numpy()
        # Recompute the weighted opponent rate by grouping each opponent's box-score row
        # under the team it faced. This avoids treating a team's own offense as its defense.
        if name == "efg_pct" and {"fgm", "fg3m", "fga"}.issubset(d.columns):
            num, den = d.fgm + 0.5 * d.fg3m, d.fga
        elif name == "tov_pct" and "tov" in d.columns:
            num, den = d.tov, d.poss_est
        elif name == "orb_pct" and "orb" in d.columns and "dreb" in d.columns:
            num, den = d.orb, d.orb + pd.Series(allowed_dreb, index=d.index)
        elif name == "ft_rate" and {"fta", "fga"}.issubset(d.columns):
            num, den = d.fta, d.fga
        else:
            continue
        factors[name + "_allowed"] = _weighted_ratio(num, den, d.weight, d.opponent, teams)

    result = pd.DataFrame({
        "team": teams, "off_adj": off.to_numpy(), "def_adj": deff.to_numpy(),
        "pace": pace.to_numpy(), "games": counts.astype(int).to_numpy(),
        "effective_games": effective.to_numpy(),
    })
    for name, values in factors.items():
        result[name] = values.to_numpy()
    return result



def estimate_home_court_points(team_games, as_of=None, prior_points=3.0, prior_games=200):
    """Estimate home advantage from prior completed non-neutral games, shrunk to 3 points."""
    if team_games.empty or "game_id" not in team_games:
        return float(prior_points)
    cutoff = _cutoff(as_of) if as_of is not None else pd.Timestamp.utcnow().tz_localize(None)
    d = team_games.loc[team_games.date < cutoff].copy()
    if "neutral_site" in d:
        d = d[d.neutral_site.fillna(True) == False]
    if not {"is_home", "is_away", "points", "game_id"}.issubset(d.columns):
        return float(prior_points)
    h = d[d.is_home == True][["game_id", "date", "points"]].rename(columns={"points": "home_points"})
    a = d[d.is_away == True][["game_id", "points"]].rename(columns={"points": "away_points"})
    paired = h.merge(a, on="game_id", how="inner").dropna().sort_values("date")
    if paired.empty:
        return float(prior_points)
    paired = paired.tail(1500)
    n = len(paired)
    observed = float((paired.home_points - paired.away_points).mean())
    estimate = (n * observed + prior_games * prior_points) / (n + prior_games)
    return float(np.clip(estimate, 1.0, 5.0))


def estimate_team_hca_from_residuals(history, team, as_of, prior_points=3.0,
                                      global_prior_games=200.0, team_prior_games=8.0,
                                      half_life_days=365.0):
    """Estimate a venue-specific HCA from prior home-game residuals only.

    Each history row is (date, home_team, actual_margin_minus_neutral_prediction).
    A recency-weighted national residual is shrunk to the 3-point prior; a team's
    estimate is then shrunk toward that national estimate. Neutral games are never
    included. Returns both the estimate and effective sample sizes for diagnostics.
    """
    cutoff = _cutoff(as_of)
    if not history:
        return {"points": float(prior_points), "team_effective_games": 0.0,
                "global_effective_games": 0.0}
    frame = pd.DataFrame(history, columns=["date", "team", "residual"])
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["residual"] = pd.to_numeric(frame["residual"], errors="coerce")
    frame = frame.dropna(subset=["date", "team", "residual"])
    frame = frame[frame.date < cutoff]
    if frame.empty:
        return {"points": float(prior_points), "team_effective_games": 0.0,
                "global_effective_games": 0.0}
    age = (cutoff - frame.date).dt.total_seconds().div(86400).clip(lower=0)
    weights = np.power(0.5, age / float(half_life_days))
    # Bound single-game residual influence; this is an HCA estimate, not a blowout model.
    residuals = frame.residual.clip(-15.0, 15.0)
    global_mean = float(np.average(residuals, weights=weights))
    global_n = float(weights.sum() ** 2 / np.square(weights).sum())
    global_hca = (global_n * global_mean + global_prior_games * prior_points) / (
        global_n + global_prior_games
    )
    subset = frame.team.astype(str).eq(str(team))
    if not subset.any():
        return {"points": float(np.clip(global_hca, -1.0, 8.0)),
                "team_effective_games": 0.0, "global_effective_games": global_n}
    team_weights = weights.loc[subset]
    team_residuals = residuals.loc[subset]
    team_mean = float(np.average(team_residuals, weights=team_weights))
    team_n = float(team_weights.sum() ** 2 / np.square(team_weights).sum())
    estimate = (team_n * team_mean + team_prior_games * global_hca) / (
        team_n + team_prior_games
    )
    return {"points": float(np.clip(estimate, -1.0, 8.0)),
            "team_effective_games": team_n, "global_effective_games": global_n}



def estimate_venue_hca_from_residuals(history, venue_id, as_of, prior_points=3.0,
                                      global_prior_games=200.0, venue_prior_games=30.0,
                                      half_life_days=730.0):
    """Estimate venue-level home residual with recency weighting and hierarchical shrinkage.

    History rows are (date, venue_id, actual home margin minus neutral prediction).
    This is a diagnostic venue proxy; it can still be confounded with the resident team.
    """
    cutoff = _cutoff(as_of)
    if not history or pd.isna(venue_id):
        return {"points": float(prior_points), "venue_effective_games": 0.0,
                "global_effective_games": 0.0}
    frame = pd.DataFrame(history, columns=["date", "venue_id", "residual"])
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["residual"] = pd.to_numeric(frame["residual"], errors="coerce")
    frame = frame.dropna(subset=["date", "venue_id", "residual"])
    frame = frame[frame.date < cutoff]
    if frame.empty:
        return {"points": float(prior_points), "venue_effective_games": 0.0,
                "global_effective_games": 0.0}
    age = (cutoff - frame.date).dt.total_seconds().div(86400).clip(lower=0)
    weights = np.power(0.5, age / float(half_life_days))
    residuals = frame.residual.clip(-15.0, 15.0)
    global_mean = float(np.average(residuals, weights=weights))
    global_n = float(weights.sum() ** 2 / np.square(weights).sum())
    global_hca = (global_n * global_mean + global_prior_games * prior_points) / (
        global_n + global_prior_games
    )
    subset = frame.venue_id.astype(str).eq(str(venue_id))
    if not subset.any():
        return {"points": float(np.clip(global_hca, -1.0, 8.0)),
                "venue_effective_games": 0.0, "global_effective_games": global_n}
    venue_weights = weights.loc[subset]
    venue_residuals = residuals.loc[subset]
    venue_mean = float(np.average(venue_residuals, weights=venue_weights))
    venue_n = float(venue_weights.sum() ** 2 / np.square(venue_weights).sum())
    estimate = (venue_n * venue_mean + venue_prior_games * global_hca) / (
        venue_n + venue_prior_games
    )
    return {"points": float(np.clip(estimate, -1.0, 8.0)),
            "venue_effective_games": venue_n, "global_effective_games": global_n}

def _four_factor_efficiencies(ratings, away, home):
    """Fit ridge regression on pregame team-games; return matchup-specific efficiencies."""
    feature_columns = [f for f in FACTOR_NAMES if f in ratings.columns]
    allowed_columns = [f + "_allowed" for f in feature_columns if f + "_allowed" in ratings.columns]
    if len(feature_columns) != 4 or len(allowed_columns) != 4:
        return None
    # Factor model needs complete factor profiles for both sides and enough history.
    x = ratings.set_index("team")
    rows = ratings.dropna(subset=feature_columns + allowed_columns)
    if len(rows) < 80:
        return None
    # The team-game training target is adjusted offensive efficiency. Defensive allowed
    # columns describe the opponent quality faced, so use league-centered inputs.
    cols = feature_columns + allowed_columns
    matrix = rows[cols].to_numpy(dtype=float)
    target = rows.off_adj.to_numpy(dtype=float)
    means = matrix.mean(axis=0)
    scales = matrix.std(axis=0)
    scales[scales < 1e-8] = 1.0
    z = (matrix - means) / scales
    design = np.column_stack([np.ones(len(z)), z])
    penalty = np.eye(design.shape[1]) * FOUR_FACTOR_RIDGE
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ target)

    def estimate(team, opponent):
        values = []
        for col in feature_columns:
            values.append(float(x.loc[team, col]))
        for col in allowed_columns:
            values.append(float(x.loc[opponent, col]))
        if not np.isfinite(values).all():
            return None
        row = (np.asarray(values) - means) / scales
        return float(np.r_[1.0, row] @ beta)

    away_eff = estimate(away, home)
    home_eff = estimate(home, away)
    if away_eff is None or home_eff is None:
        return None
    return away_eff, home_eff


def predict_matchup(ratings, away, home, neutral=False,
                    home_court_points=HOME_COURT_POINTS,
                    margin_sd=MARGIN_SD_PROVISIONAL, use_four_factors=False):
    if ratings.empty:
        raise ValueError("No historical games available before prediction date.")
    if margin_sd <= 0:
        raise ValueError("margin_sd must be positive.")
    x = ratings.set_index("team")
    if away not in x.index or home not in x.index:
        raise ValueError("One or both teams lack pregame ratings.")
    a, h = x.loc[away], x.loc[home]
    pace = float(np.clip((a.pace + h.pace) / 2, 55, 82))
    league = float((ratings.off_adj.mean() + ratings.def_adj.mean()) / 2)
    away_base = float(np.clip(a.off_adj + h.def_adj - league, 80, 135))
    home_base = float(np.clip(h.off_adj + a.def_adj - league, 80, 135))
    factor = _four_factor_efficiencies(ratings, away, home) if use_four_factors else None
    if factor is not None:
        away_factor, home_factor = factor
        away_eff = (1 - FOUR_FACTOR_BLEND) * away_base + FOUR_FACTOR_BLEND * away_factor
        home_eff = (1 - FOUR_FACTOR_BLEND) * home_base + FOUR_FACTOR_BLEND * home_factor
    else:
        away_factor = home_factor = None
        away_eff, home_eff = away_base, home_base
    away_eff = float(np.clip(away_eff, 80, 135))
    home_eff = float(np.clip(home_eff, 80, 135))
    base_away, base_home = pace * away_eff / 100, pace * home_eff / 100
    hca = 0.0 if neutral else float(home_court_points)
    ap, hp = base_away - hca / 2, base_home + hca / 2
    margin = hp - ap
    probability = 0.5 * (1 + math.erf(margin / (float(margin_sd) * math.sqrt(2))))
    return {
        "away_points": float(ap), "home_points": float(hp),
        "total": float(ap + hp), "home_margin": float(margin),
        "home_spread": float(-margin), "home_win_prob": float(probability),
        "away_win_prob": float(1 - probability), "possessions": pace,
        "away_games": int(a.games), "home_games": int(h.games),
        "four_factor_model_used": factor is not None,
        "four_factor_blend": FOUR_FACTOR_BLEND if factor is not None else 0.0,
        "away_four_factor_efficiency": None if away_factor is None else float(away_factor),
        "home_four_factor_efficiency": None if home_factor is None else float(home_factor),
        "probability_status": "PROVISIONAL - not calibrated",
    }
