"""Out-of-sample benchmark for archived Bart Torvik ratings."""
import re
import unicodedata
import numpy as np
import pandas as pd

from .backtest import build_game_table
from .model import estimate_home_court_points_by_team


def _team_key(value):
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    text = text.lower().replace("&", " and ")
    text = re.sub(r"\buniversity\b", "", text)
    text = re.sub(r"\b(st|saint)\b", "saint", text)
    return re.sub(r"[^a-z0-9]", "", text)


def evaluate_torvik_backtest(team_games, archive, max_games=1500):
    """Evaluate latest strictly pregame Torvik snapshot vs actual results.

    This is a Torvik-only benchmark. It does not blend Torvik into CBB Quant.
    Games without both teams in a dated snapshot are reported as unmatched.
    """
    if archive is None or archive.empty:
        return pd.DataFrame(), {"error": "No dated Torvik archive is loaded."}
    required = {"team", "date", "adj_o", "adj_d", "tempo"}
    if not required.issubset(archive.columns):
        return pd.DataFrame(), {"error": "Torvik archive is missing required rating columns."}
    table, audit = build_game_table(team_games, return_audit=True)
    if table.empty:
        return pd.DataFrame(), {"error": "No valid paired games available.", "game_audit": audit}
    archive_dates = pd.to_datetime(archive.date).dt.normalize()
    first_snapshot, last_snapshot = archive_dates.min(), archive_dates.max()
    # Do not extrapolate a stale April 2023 snapshot into later seasons.
    table = table[(table.date > first_snapshot) & (table.date <= last_snapshot)].copy()
    if max_games:
        table = table.tail(int(max_games)).copy()
    if table.empty:
        return pd.DataFrame(), {
            "error": "No games fall inside the dated Torvik archive coverage window.",
            "archive_start": str(first_snapshot.date()),
            "archive_end": str(last_snapshot.date()),
            "game_pair_audit": audit,
        }
    snapshots = {}
    for snapshot_date, frame in archive.groupby("date"):
        temp = frame.copy()
        temp["_key"] = temp.team.map(_team_key)
        snapshots[pd.Timestamp(snapshot_date).normalize()] = temp.drop_duplicates("_key", keep="last").set_index("_key")
    snapshot_dates = sorted(snapshots)
    rows, missing_team_rows, no_snapshot = [], 0, 0
    for snapshot_game_date, slate in table.groupby("date", sort=True):
      hca_by_team = estimate_home_court_points_by_team(team_games, snapshot_game_date, slate.home.astype(str).unique().tolist())
      for game in slate.itertuples(index=False):
        eligible_dates = [d for d in snapshot_dates if d < pd.Timestamp(game.date).normalize()]
        if not eligible_dates:
            no_snapshot += 1
            continue
        snap_date = eligible_dates[-1]
        snap = snapshots[snap_date]
        home_key, away_key = _team_key(game.home), _team_key(game.away)
        if home_key not in snap.index or away_key not in snap.index:
            missing_team_rows += 1
            continue
        h, a = snap.loc[home_key], snap.loc[away_key]
        if isinstance(h, pd.DataFrame) or isinstance(a, pd.DataFrame):
            missing_team_rows += 1
            continue
        pace = float(np.clip((float(h.tempo) + float(a.tempo)) / 2, 55, 82))
        league = float((archive.loc[archive.date == snap_date, "adj_o"].mean()
                       + archive.loc[archive.date == snap_date, "adj_d"].mean()) / 2)
        away_eff = float(np.clip(float(a.adj_o) + float(h.adj_d) - league, 80, 135))
        home_eff = float(np.clip(float(h.adj_o) + float(a.adj_d) - league, 80, 135))
        hca = 0.0 if game.neutral else hca_by_team.get(str(game.home), 3.0)
        pred_away = pace * away_eff / 100 - hca / 2
        pred_home = pace * home_eff / 100 + hca / 2
        actual_margin = game.home_points - game.away_points
        actual_total = game.home_points + game.away_points
        rows.append({
            "game_id": game.game_id, "date": game.date, "home": game.home, "away": game.away,
            "torvik_snapshot_date": snap_date, "torvik_home_margin": pred_home - pred_away,
            "torvik_total": pred_home + pred_away, "actual_margin": actual_margin,
            "actual_total": actual_total, "margin_error": pred_home - pred_away - actual_margin,
            "total_error": pred_home + pred_away - actual_total, "neutral": game.neutral,
        })
    forecasts = pd.DataFrame(rows)
    metrics = {
        "games_evaluated": int(len(forecasts)),
        "candidate_games_in_archive_window": int(len(table)),
        "archive_start": str(first_snapshot.date()),
        "archive_end": str(last_snapshot.date()),
        "coverage_pct": float(100 * len(forecasts) / len(table)) if len(table) else 0.0,
        "games_without_prior_snapshot": int(no_snapshot),
        "games_with_unmatched_team_names": int(missing_team_rows),
        "game_pair_audit": audit,
        "note": "Torvik-only benchmark using strictly pregame archived snapshots. Not a CBB Quant blend and not evidence of betting profitability.",
    }
    if not forecasts.empty:
        metrics["spread_mae"] = float(forecasts.margin_error.abs().mean())
        metrics["spread_bias_actual_minus_predicted"] = float(-forecasts.margin_error.mean())
        metrics["total_mae"] = float(forecasts.total_error.abs().mean())
        metrics["total_bias_actual_minus_predicted"] = float(-forecasts.total_error.mean())
        metrics["snapshot_start"] = str(forecasts.torvik_snapshot_date.min().date())
        metrics["snapshot_end"] = str(forecasts.torvik_snapshot_date.max().date())
    return forecasts, metrics
