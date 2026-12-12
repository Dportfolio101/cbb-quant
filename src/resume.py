"""Résumé and conference context metrics; these are not score-projection inputs."""
import math
import numpy as np
import pandas as pd


def estimate_wab(team_games, ratings, as_of=None, bubble_rank=45,
                 home_court_points=3.0, margin_sd=11.5, d1_teams=None):
    """Estimate WAB using the model's 45th-ranked power profile as a bubble proxy.

    This is explicitly NOT NCAA NET-based WAB. It compares actual wins with
    the expected wins of a hypothetical bubble-quality team facing each team's
    same opponents at the same home/away/neutral locations.
    """
    if team_games.empty or ratings.empty:
        return pd.DataFrame()
    cutoff = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.utcnow()
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert(None)
    d = team_games.loc[team_games.date < cutoff].copy()
    if d1_teams is not None:
        d1 = set(map(str, d1_teams))
        d = d[d.team.astype(str).isin(d1) & d.opponent.astype(str).isin(d1)]
    if "season" in d and not d.empty:
        d = d[d.season == d.season.max()]
    elif not d.empty:
        season_year = d.date.dt.year + (d.date.dt.month >= 7).astype(int)
        d = d[season_year == season_year.max()]
    if "neutral_site" in d:
        d = d[d.neutral_site.notna()]
    required = {"team", "opponent", "points", "opp_points", "date"}
    if not required.issubset(d.columns):
        return pd.DataFrame()
    current_teams = set(d.team.astype(str)) | set(d.opponent.astype(str))
    power = ratings[ratings.team.astype(str).isin(current_teams)].copy()
    power["net_rating"] = power.off_adj - power.def_adj
    power = power.sort_values("net_rating", ascending=False).reset_index(drop=True)
    if len(power) < bubble_rank:
        return pd.DataFrame()
    bubble_net = float(power.iloc[bubble_rank - 1].net_rating)
    net = power.set_index("team").net_rating
    d = d[d.opponent.isin(net.index)].copy()
    d["opponent_net"] = d.opponent.map(net)
    if "neutral_site" in d:
        neutral = d.neutral_site.fillna(False).astype(bool)
    else:
        neutral = pd.Series(False, index=d.index)
    if "is_home" in d and "is_away" in d:
        venue = np.where(neutral, 0.0, np.where(d.is_home.astype(bool), home_court_points,
                                               np.where(d.is_away.astype(bool), -home_court_points, 0.0)))
    else:
        venue = np.zeros(len(d))
    expected_margin = (bubble_net - d.opponent_net.to_numpy()) * 0.70 + venue
    z = expected_margin / (margin_sd * math.sqrt(2.0))
    bubble_win_prob = np.array([0.5 * (1.0 + math.erf(float(v))) for v in z])
    d["actual_win"] = (d.points > d.opp_points).astype(float)
    d["bubble_expected_win"] = bubble_win_prob
    result = d.groupby("team").agg(actual_wins=("actual_win", "sum"),
                                    bubble_expected_wins=("bubble_expected_win", "sum"),
                                    games=("actual_win", "size")).reset_index()
    result["wab_estimate"] = result.actual_wins - result.bubble_expected_wins
    result["bubble_power_rank"] = bubble_rank
    result["wab_method"] = "CBB Quant estimate; model power-rank-45 proxy, not NCAA NET-based WAB"
    return result.sort_values("wab_estimate", ascending=False).reset_index(drop=True)


def conference_power_ratings(ratings, standings):
    """Aggregate team power by ESPN conference and rank teams within conferences."""
    if ratings.empty or standings.empty:
        return pd.DataFrame(), pd.DataFrame()
    team_col = "team_display_name" if "team_display_name" in standings else "team_name"
    conf_col = "group_name" if "group_name" in standings else "group_short_name"
    if team_col not in standings or conf_col not in standings:
        return pd.DataFrame(), pd.DataFrame()
    mapping = standings[[team_col, conf_col]].dropna().drop_duplicates(team_col)
    mapping = mapping.rename(columns={team_col: "team", conf_col: "conference"})
    joined = ratings.merge(mapping, on="team", how="inner")
    if joined.empty:
        return pd.DataFrame(), pd.DataFrame()
    joined["net_rating"] = joined.off_adj - joined.def_adj
    joined["conference_team_rank"] = joined.groupby("conference").net_rating.rank(
        method="min", ascending=False).astype(int)
    conf = joined.groupby("conference").agg(
        teams=("team", "nunique"), mean_net_rating=("net_rating", "mean"),
        top_five_mean_net=("net_rating", lambda x: x.nlargest(min(5, len(x))).mean()),
        median_net_rating=("net_rating", "median")).reset_index()
    conf["conference_power_rank"] = conf.mean_net_rating.rank(
        method="min", ascending=False).astype(int)
    return (conf.sort_values("conference_power_rank"),
            joined.sort_values(["conference", "conference_team_rank"]))



def project_end_season_wab(team_games, future_schedule, ratings, as_of=None,
                           bubble_rank=45, home_court_points=3.0, margin_sd=11.5, d1_teams=None):
    """Project final WAB as current WAB plus remaining schedule expected-result value."""
    current = estimate_wab(team_games, ratings, as_of, bubble_rank,
                           home_court_points, margin_sd, d1_teams)
    if current.empty:
        return pd.DataFrame()
    if future_schedule.empty:
        current["projected_final_wab"] = current.wab_estimate
        current["remaining_games"] = 0
        return current
    cutoff = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.utcnow()
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert(None)
    future = future_schedule.copy()
    future["date"] = pd.to_datetime(future["date"], errors="coerce")
    future = future[future.date >= cutoff]
    if d1_teams is not None:
        d1 = set(map(str, d1_teams))
        future = future[future.home_display_name.astype(str).isin(d1) & future.away_display_name.astype(str).isin(d1)]
    if "season" in future and "season" in team_games and not team_games.empty:
        current_season = team_games.loc[team_games.date < cutoff, "season"].max()
        future = future[future.season == current_season]
    if "status_type_completed" in future:
        future = future[future.status_type_completed.fillna(False) == False]
    if "status_type_state" in future:
        future = future[future.status_type_state.astype(str).str.lower().eq("pre")]
    if future.empty:
        current["projected_final_wab"] = current.wab_estimate
        current["remaining_games"] = 0
        return current
    active_teams = set(current.team.astype(str)) | set(future.home_display_name.astype(str)) | set(future.away_display_name.astype(str))
    power = ratings[ratings.team.astype(str).isin(active_teams)].copy()
    power["net_rating"] = power.off_adj - power.def_adj
    power = power.set_index("team")
    if len(power) < bubble_rank:
        return pd.DataFrame()
    bubble_net = float(power.net_rating.sort_values(ascending=False).iloc[bubble_rank - 1])
    expected_team = {}
    expected_bubble = {}
    remaining = {}
    for game in future.itertuples(index=False):
        home = str(game.home_display_name)
        away = str(game.away_display_name)
        if home not in power.index or away not in power.index:
            continue
        neutral_value = getattr(game, "neutral_site", False)
        neutral = False if pd.isna(neutral_value) else bool(neutral_value)
        hca = 0.0 if neutral else float(home_court_points)
        home_net = float(power.loc[home, "net_rating"])
        away_net = float(power.loc[away, "net_rating"])
        home_p = 0.5 * (1 + math.erf(((home_net - away_net) * 0.70 + hca) /
                                     (margin_sd * math.sqrt(2))))
        bubble_home_p = 0.5 * (1 + math.erf(((bubble_net - away_net) * 0.70 + hca) /
                                            (margin_sd * math.sqrt(2))))
        bubble_away_p = 0.5 * (1 + math.erf(((bubble_net - home_net) * 0.70 - hca) /
                                            (margin_sd * math.sqrt(2))))
        for team, team_p, bubble_p in ((home, home_p, bubble_home_p),
                                       (away, 1 - home_p, bubble_away_p)):
            expected_team[team] = expected_team.get(team, 0.0) + team_p
            expected_bubble[team] = expected_bubble.get(team, 0.0) + bubble_p
            remaining[team] = remaining.get(team, 0) + 1
    current["projected_team_wins"] = current.actual_wins + current.team.map(expected_team).fillna(0.0)
    current["projected_bubble_wins"] = current.bubble_expected_wins + current.team.map(expected_bubble).fillna(0.0)
    current["projected_final_wab"] = current.projected_team_wins - current.projected_bubble_wins
    current["remaining_games"] = current.team.map(remaining).fillna(0).astype(int)
    current["wab_method"] = current.wab_method + "; final WAB includes model win-probability projections for remaining schedule"
    return current.sort_values("projected_final_wab", ascending=False).reset_index(drop=True)
