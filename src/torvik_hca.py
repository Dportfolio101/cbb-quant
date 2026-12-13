"""Opponent-adjusted venue residuals from free Bart Torvik team-game data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import requests

URL = "https://barttorvik.com/getgamestats.php"
COLUMNS = [
    "date","type","team","conf","opp","venue","result","adj_oe","adj_de","oe",
    "off_efg","off_to","off_or","off_ftr","de","def_efg","def_to","def_or",
    "def_ftr","game_score","opp_conf","quad","year","tempo","muid","coach",
    "opp_coach","margin","win_prob","game_stats","overtimes",
]


def parse_game_stats(payload):
    """Parse Torvik's headerless 31-column JSON; reject unknown schema versions."""
    rows = json.loads(payload) if isinstance(payload, str) else payload
    if not isinstance(rows, list):
        raise ValueError("Torvik game stats response must be a JSON array.")
    if any(not isinstance(row, (list, tuple)) or len(row) != 31 for row in rows):
        raise ValueError("Torvik game stats schema changed; expected 31 fields.")
    frame = pd.DataFrame(rows, columns=COLUMNS)
    if frame.empty:
        return frame
    frame["date"] = pd.to_datetime(frame.date, errors="coerce", format="mixed")
    for col in ("adj_oe","adj_de","oe","de","tempo"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["team"] = frame.team.astype("string").str.strip()
    frame["opp"] = frame.opp.astype("string").str.strip()
    frame["venue"] = frame.venue.astype("string").str.upper().str.strip()
    frame = frame.dropna(subset=["date","team","opp","muid","adj_oe","adj_de","oe","de","tempo"])
    frame = frame[frame.venue.isin(["H","A","N"]) & frame.tempo.between(45,90)]
    return frame.reset_index(drop=True)


def download_game_stats(start_year=2015, end_year=None, data_dir="data/raw",
                        session=None, timeout=60):
    """Download/cache per-team game logs. Years use Torvik's season-ending convention."""
    end_year = int(end_year or (pd.Timestamp.utcnow().year + 1))
    start_year = int(start_year)
    if start_year < 2008 or end_year < start_year or end_year > pd.Timestamp.utcnow().year + 1:
        raise ValueError("Invalid Torvik season range.")
    dest = Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    client = session or requests.Session()
    downloaded, missing = [], []
    for year in range(start_year, end_year + 1):
        path = dest / f"torvik_game_stats_{year}.json"
        if path.exists() and path.stat().st_size:
            continue
        response = client.get(URL, params={"year": year, "json": 1},
                              headers={"User-Agent":"Mozilla/5.0 (compatible; CBBQuant/1.0)"},
                              timeout=timeout)
        if response.status_code == 404:
            missing.append(year)
            continue
        response.raise_for_status()
        frame = parse_game_stats(response.text)
        if frame.empty:
            missing.append(year)
            continue
        path.write_text(response.text, encoding="utf-8")
        downloaded.append(path.name)
    return downloaded, missing


def load_game_stats(data_dir="data/raw"):
    frames = []
    for path in sorted(Path(data_dir).glob("torvik_game_stats_*.json")):
        frame = parse_game_stats(path.read_text(encoding="utf-8"))
        if not frame.empty:
            frames.append(frame)
    return (pd.concat(frames, ignore_index=True)
            .drop_duplicates(["muid","team"], keep="last")
            .sort_values(["date","muid","team"]).reset_index(drop=True)) if frames else pd.DataFrame()


def estimate_hca(frame, as_of, teams=None, prior_points=3.0,
                 league_prior_games=200.0, team_prior_games=20.0,
                 half_life_days=240.0):
    """Estimate team HCA from Torvik's pregame adjusted profiles and actual game efficiency.

    For each team-game, neutral expected net efficiency is:
    (team AdjOE - opponent AdjOE) + (opponent AdjDE - team AdjDE).
    The residual is actual OE-DE minus that expectation, scaled by game tempo.
    A team's home/away residual difference is halved and shrunk toward the
    league prior. Strictly same-day/future observations are excluded.
    """
    requested = [str(t) for t in (teams or [])]
    fallback = {t: float(prior_points) for t in requested}
    needed = {"date","team","opp","venue","adj_oe","adj_de","oe","de","tempo","muid"}
    if frame is None or frame.empty or not needed.issubset(frame.columns):
        return fallback
    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert(None)
    d = frame.copy()
    d["date"] = pd.to_datetime(d.date, errors="coerce")
    d = d[d.date < cutoff].copy()
    d["venue"] = d.venue.astype(str).str.upper()
    d = d[d.venue.isin(["H","A"])].dropna(subset=list(needed))
    if d.empty:
        return fallback
    # Only use games with a reciprocal opponent row, avoiding one-sided or corrupt logs.
    d = d.drop_duplicates(["muid","team"], keep="last")
    opponent = d[["muid","team","adj_oe","adj_de"]].rename(
        columns={"team":"opp","adj_oe":"opp_adj_oe","adj_de":"opp_adj_de"})
    d = d.merge(opponent, on=["muid","opp"], how="inner", validate="many_to_one")
    neutral_expected = (d.adj_oe - d.opp_adj_oe) + (d.opp_adj_de - d.adj_de)
    d["residual"] = ((d.oe - d.de) - neutral_expected) * d.tempo / 100.0
    age = (cutoff - d.date).dt.total_seconds().div(86400).clip(lower=0)
    d["weight"] = np.power(0.5, age / float(half_life_days))
    d = d.replace([np.inf,-np.inf], np.nan).dropna(subset=["residual","weight"])
    if d.empty:
        return fallback
    summaries = {}
    for (team, venue), group in d.groupby(["team","venue"]):
        w = group.weight.to_numpy(float)
        summaries[(str(team),venue)] = (
            float(np.average(group.residual, weights=w)),
            float(w.sum()**2 / np.square(w).sum()),
        )
    observed = {}
    for team in d.team.astype(str).unique():
        h, a = summaries.get((team,"H")), summaries.get((team,"A"))
        if h is None or a is None:
            continue
        n = min(h[1],a[1])
        if n >= 3:
            observed[team] = (float(np.clip((h[0]-a[0])/2,-2,8)), min(n,30))
    if observed:
        n = sum(v[1] for v in observed.values())
        raw = sum(v[0]*v[1] for v in observed.values()) / n
        league = float(np.clip((n*raw+league_prior_games*prior_points)/(n+league_prior_games),-2,8))
    else:
        league = float(prior_points)
    result = {t: league for t in (requested or d.team.astype(str).unique().tolist())}
    for team, (effect,n) in observed.items():
        if team in result:
            result[team] = float(np.clip((n*effect+team_prior_games*league)/(n+team_prior_games),-2,8))
    return result



def compare_hca_backtest(team_games, torvik_games, max_games=1500, min_team_games=3):
    """Paired chronological test: same neutral model, different HCA estimates."""
    from .backtest import build_game_table
    from .model import ratings_as_of, predict_matchup, estimate_home_court_points_by_team

    table, audit = build_game_table(team_games, return_audit=True)
    if table.empty or torvik_games is None or torvik_games.empty:
        return pd.DataFrame(), {"error": "Paired ESPN games and Torvik game logs are required."}
    if max_games:
        table = table.tail(int(max_games)).copy()
    rows = []
    for date, slate in table.groupby("date", sort=True):
        ratings = ratings_as_of(team_games, date)
        if ratings.empty:
            continue
        eligible = set(ratings.loc[ratings.games >= min_team_games, "team"].astype(str))
        homes = slate.home.astype(str).unique().tolist()
        internal = estimate_home_court_points_by_team(team_games, date, homes)
        external = estimate_hca(torvik_games, date, homes)
        for game in slate.itertuples(index=False):
            if str(game.home) not in eligible or str(game.away) not in eligible:
                continue
            try:
                neutral_pred = predict_matchup(ratings, str(game.away), str(game.home), neutral=True)
            except (ValueError, KeyError):
                continue
            base_margin = float(neutral_pred["home_margin"])
            actual = float(game.home_points - game.away_points)
            for method, estimates in (("internal_split", internal), ("torvik_adjusted_residual", external)):
                hca = 0.0 if game.neutral else float(estimates.get(str(game.home), 3.0))
                predicted = base_margin + hca
                rows.append({
                    "game_id": game.game_id, "date": date, "home": game.home,
                    "away": game.away, "method": method, "neutral": bool(game.neutral),
                    "neutral_base_margin": base_margin, "estimated_hca": hca,
                    "predicted_margin": predicted, "actual_margin": actual,
                    "margin_error": predicted - actual,
                })
    forecasts = pd.DataFrame(rows)
    if forecasts.empty:
        return forecasts, {"error": "No eligible paired forecasts were generated.", "game_pair_audit": audit}
    metrics = {"games": int(forecasts.game_id.nunique()), "game_pair_audit": audit,
               "methods": {}, "note": "Paired chronological comparison; Torvik HCA is never estimated from same-day or future games."}
    for method, frame in forecasts.groupby("method"):
        metrics["methods"][method] = {
            "forecasts": int(len(frame)),
            "spread_mae": float(frame.margin_error.abs().mean()),
            "spread_rmse": float(np.sqrt(np.mean(np.square(frame.margin_error)))),
            "bias_predicted_minus_actual": float(frame.margin_error.mean()),
            "mean_hca_non_neutral": float(frame.loc[~frame.neutral, "estimated_hca"].mean()) if (~frame.neutral).any() else None,
        }
    return forecasts, metrics
