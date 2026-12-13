"""Opponent-adjusted team strength and a pregame-only four-factor matchup layer."""
import math
import re
import unicodedata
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
    cutoff = _cutoff(as_of) if as_of is not None else pd.Timestamp.now(tz='UTC').tz_localize(None)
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




def estimate_home_court_from_residuals(residuals, as_of=None, home_teams=None,
                                       prior_points=3.0, prior_games=200,
                                       team_prior_games=20, half_life_days=180):
    """Estimate team HCA from prior-date, opponent-adjusted neutral-margin residuals.

    residuals contains one row per team-game with columns date, team, venue
    ('home'/'away'), and residual in that team's perspective. Comparing a
    team's home residual mean with its away residual mean removes much of the
    schedule/team-strength signal before estimating venue effects.
    """
    if half_life_days <= 0 or prior_games < 0 or team_prior_games < 0:
        raise ValueError("Invalid home-court decay or shrinkage prior.")
    requested = [str(t) for t in (home_teams or [])]
    fallback = {team: float(prior_points) for team in requested}
    required = {"date", "team", "venue", "residual"}
    if residuals is None or residuals.empty or not required.issubset(residuals.columns):
        return fallback
    cutoff = _cutoff(as_of) if as_of is not None else pd.Timestamp.now(tz='UTC').tz_localize(None)
    d = residuals.loc[residuals.date < cutoff].copy()
    d["team"] = d.team.astype(str)
    d["residual"] = pd.to_numeric(d.residual, errors="coerce")
    d = d[d.venue.isin(["home", "away"]) & d.residual.notna()]
    if d.empty:
        return fallback
    d = d.sort_values("date").tail(12000).copy()
    age = (cutoff - d.date).dt.total_seconds().div(86400).clip(lower=0)
    d["weight"] = np.power(0.5, age / float(half_life_days))
    grouped = d.groupby(["team", "venue"], sort=False)
    summary = grouped.agg(
        weighted_residual=("residual", lambda x: float(np.dot(x, d.loc[x.index, "weight"]))),
        weight_sum=("weight", "sum"),
        weight_sq_sum=("weight", lambda x: float(np.square(x).sum())),
    )
    summary["mean_residual"] = summary.weighted_residual / summary.weight_sum
    summary["effective_n"] = np.square(summary.weight_sum) / summary.weight_sq_sum.clip(lower=1e-12)

    effects = []
    for team in summary.index.get_level_values(0).unique():
        try:
            h, a = summary.loc[(team, "home")], summary.loc[(team, "away")]
        except KeyError:
            continue
        n_eff = min(float(h.effective_n), float(a.effective_n))
        if n_eff < 2:
            continue
        effect = float(np.clip((float(h.mean_residual) - float(a.mean_residual)) / 2.0, -2.0, 7.0))
        effects.append((effect, min(n_eff, 20.0)))
    if effects:
        n = sum(weight for _, weight in effects)
        observed = sum(effect * weight for effect, weight in effects) / n
        league = (n * observed + prior_games * prior_points) / (n + prior_games)
        league = float(np.clip(league, -2.0, 7.0))
    else:
        league = float(prior_points)
    teams = requested or d.team.unique().tolist()
    result = {team: league for team in teams}
    for team in result:
        try:
            h, a = summary.loc[(team, "home")], summary.loc[(team, "away")]
        except KeyError:
            continue
        n_eff = min(float(h.effective_n), float(a.effective_n))
        observed = float(np.clip((float(h.mean_residual) - float(a.mean_residual)) / 2.0, -2.0, 7.0))
        result[team] = float(np.clip(
            (n_eff * observed + team_prior_games * league) / (n_eff + team_prior_games),
            -2.0, 7.0
        ))
    return result


def estimate_home_court_points_by_team(team_games, as_of=None, home_teams=None,
                                       prior_points=3.0, prior_games=200,
                                       team_prior_games=20, half_life_days=180):
    """Estimate team HCA from prior non-neutral games with recency weighting and shrinkage.

    A team's home-minus-away scoring-margin split is used rather than raw home
    margin alone. This controls some opponent/schedule imbalance; recency weights
    make the estimate adapt as teams, coaches, venues, and rosters change.
    Effective sample sizes (rather than raw counts) govern both shrinkage stages.
    """
    if half_life_days <= 0 or prior_games < 0 or team_prior_games < 0:
        raise ValueError("Invalid home-court decay or shrinkage prior.")
    if team_games.empty or "game_id" not in team_games:
        return {str(t): float(prior_points) for t in (home_teams or [])}
    cutoff = _cutoff(as_of) if as_of is not None else pd.Timestamp.now(tz='UTC').tz_localize(None)
    d = team_games.loc[team_games.date < cutoff].copy()
    if "neutral_site" in d:
        d = d[d.neutral_site.notna() & ~d.neutral_site.astype(bool)]
    required = {"is_home", "is_away", "points", "opp_points", "game_id", "team", "date"}
    if not required.issubset(d.columns) or d.empty:
        return {str(t): float(prior_points) for t in (home_teams or [])}
    d["team"] = d.team.astype(str)
    d["margin"] = pd.to_numeric(d.points, errors="coerce") - pd.to_numeric(d.opp_points, errors="coerce")
    d["venue"] = np.where(d.is_home == True, "home", np.where(d.is_away == True, "away", "other"))
    d = d[d.venue.isin(["home", "away"]) & d.margin.notna()]
    if d.empty:
        return {str(t): float(prior_points) for t in (home_teams or [])}
    # Bound compute and prevent very old seasons from dominating current venue estimates.
    recent_ids = (d[["game_id", "date"]].drop_duplicates("game_id")
                  .sort_values("date").tail(1500).game_id)
    d = d[d.game_id.isin(set(recent_ids))].copy()
    age_days = (cutoff - d.date).dt.total_seconds().div(86400).clip(lower=0)
    d["recency_weight"] = np.power(0.5, age_days / float(half_life_days))
    d["weighted_margin"] = d.margin * d.recency_weight
    grouped = d.groupby(["team", "venue"], sort=False)
    summary = grouped.agg(
        weighted_margin=("weighted_margin", "sum"),
        weight_sum=("recency_weight", "sum"),
        weight_sq_sum=("recency_weight", lambda x: float(np.square(x).sum())),
    )
    summary["mean_margin"] = summary.weighted_margin / summary.weight_sum
    summary["effective_n"] = np.square(summary.weight_sum) / summary.weight_sq_sum.clip(lower=1e-12)

    team_effects = []
    for team in summary.index.get_level_values(0).unique():
        try:
            h = summary.loc[(team, "home")]
            a = summary.loc[(team, "away")]
        except KeyError:
            continue
        effective_n = min(float(h.effective_n), float(a.effective_n))
        if effective_n < 3:
            continue
        effect = float(np.clip((float(h.mean_margin) - float(a.mean_margin)) / 2.0, 0.0, 5.0))
        team_effects.append((effect, min(effective_n, 20.0)))
    if team_effects:
        weight_sum = sum(weight for _, weight in team_effects)
        observed_league = sum(effect * weight for effect, weight in team_effects) / weight_sum
        league_estimate = (weight_sum * observed_league + prior_games * prior_points) / (weight_sum + prior_games)
        league_estimate = float(np.clip(league_estimate, 0.0, 5.0))
    else:
        league_estimate = float(prior_points)
    if home_teams is None:
        home_teams = d.team.unique().tolist()
    result = {str(t): league_estimate for t in home_teams}
    for team in result:
        try:
            h = summary.loc[(team, "home")]
            a = summary.loc[(team, "away")]
        except KeyError:
            continue
        effective_n = min(float(h.effective_n), float(a.effective_n))
        team_observed = float(np.clip((float(h.mean_margin) - float(a.mean_margin)) / 2.0, 0.0, 5.0))
        result[team] = float(np.clip(
            (effective_n * team_observed + team_prior_games * league_estimate)
            / (effective_n + team_prior_games), 0.0, 5.0
        ))
    return result


def estimate_home_court_points(team_games, as_of=None, home_team=None,
                               prior_points=3.0, prior_games=200,
                               team_prior_games=20):
    """Estimate league or one team's home-court advantage using prior non-neutral games."""
    key = str(home_team) if home_team is not None else "__league_baseline__"
    estimates = estimate_home_court_points_by_team(
        team_games, as_of, [key], prior_points, prior_games, team_prior_games
    )
    return float(estimates.get(key, prior_points))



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


def _team_match_key(value):
    """Normalize common ESPN/Torvik naming differences without fuzzy guessing."""
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    text = text.lower().replace("&", " and ")
    text = re.sub(r"\b(university|of|the)\b", "", text)
    text = re.sub(r"\b(st|saint)\b", "saint", text)
    key = re.sub(r"[^a-z0-9]", "", text)
    aliases = {
        "uconn": "connecticut", "connecticut": "connecticut",
        "olemiss": "mississippi", "mississippi": "mississippi",
        "smu": "southernmethodist", "southernmethodist": "southernmethodist",
        "lsu": "louisianastate", "louisianastate": "louisianastate",
        "unc": "northcarolina", "northcarolina": "northcarolina",
        "ncstate": "northcarolinastate", "northcarolinastate": "northcarolinastate",
        "ucf": "centralflorida", "centralflorida": "centralflorida",
        "utsa": "texassanantonio", "texassanantonio": "texassanantonio",
        "tcu": "texaschristian", "texaschristian": "texaschristian",
        "byu": "brighamyoung", "brighamyoung": "brighamyoung",
        "vcu": "virginiacommonwealth", "virginiacommonwealth": "virginiacommonwealth",
        "unlv": "nevadaLasVegas".lower(), "nevadalasvegas": "nevadalasvegas",
        "pitt": "pittsburgh", "pittsburgh": "pittsburgh",
        "miami": "miamifl", "miamifl": "miamifl",
    }
    return aliases.get(key, key)


def _torvik_team_index(torvik_ratings):
    if torvik_ratings is None or torvik_ratings.empty:
        return {}
    required = {"team", "torvik_adj_o", "torvik_adj_d"}
    if not required.issubset(torvik_ratings.columns):
        return {}
    indexed = {}
    for row in torvik_ratings.itertuples(index=False):
        key = _team_match_key(row.team)
        if key and key not in indexed:
            indexed[key] = row
        elif key:
            # Ambiguous normalized keys are deliberately removed rather than guessed.
            indexed[key] = None
    return {key: value for key, value in indexed.items() if value is not None}


def predict_matchup(ratings, away, home, neutral=False,
                    home_court_points=HOME_COURT_POINTS,
                    margin_sd=MARGIN_SD_PROVISIONAL, use_four_factors=False,
                    torvik_ratings=None, torvik_weight=0.25):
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
    torvik_used = False
    torvik_match_coverage = 0
    if torvik_ratings is not None and not torvik_ratings.empty:
        if not 0.0 <= float(torvik_weight) <= 1.0:
            raise ValueError("torvik_weight must be between 0 and 1.")
        torvik_index = _torvik_team_index(torvik_ratings)
        torvik_away = torvik_index.get(_team_match_key(away))
        torvik_home = torvik_index.get(_team_match_key(home))
        torvik_match_coverage = int(torvik_away is not None) + int(torvik_home is not None)
        if torvik_away is not None and torvik_home is not None and torvik_weight > 0:
            torvik_league = float((pd.to_numeric(torvik_ratings.torvik_adj_o, errors="coerce").mean()
                                   + pd.to_numeric(torvik_ratings.torvik_adj_d, errors="coerce").mean()) / 2)
            torvik_away_eff = float(torvik_away.torvik_adj_o) + float(torvik_home.torvik_adj_d) - torvik_league
            torvik_home_eff = float(torvik_home.torvik_adj_o) + float(torvik_away.torvik_adj_d) - torvik_league
            weight = float(torvik_weight)
            away_base = (1 - weight) * away_base + weight * torvik_away_eff
            home_base = (1 - weight) * home_base + weight * torvik_home_eff
            torvik_used = True
            torvik_tempos = [getattr(torvik_away, "torvik_tempo", np.nan),
                             getattr(torvik_home, "torvik_tempo", np.nan)]
            valid_tempos = [float(v) for v in torvik_tempos if pd.notna(v) and np.isfinite(float(v))]
            if len(valid_tempos) == 2:
                torvik_pace = float(np.mean(valid_tempos))
                pace = float(np.clip((1 - weight) * pace + weight * torvik_pace, 55, 82))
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
        "torvik_model_used": torvik_used, "torvik_team_match_count": torvik_match_coverage,
        "torvik_blend_weight": float(torvik_weight) if torvik_used else 0.0,
        "four_factor_blend": FOUR_FACTOR_BLEND if factor is not None else 0.0,
        "away_four_factor_efficiency": None if away_factor is None else float(away_factor),
        "home_four_factor_efficiency": None if home_factor is None else float(home_factor),
        "probability_status": "PROVISIONAL - not calibrated",
    }
