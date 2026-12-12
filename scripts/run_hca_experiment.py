"""Compare global versus team-specific HCA on a strictly chronological D1 sample."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (
    load_team_games, load_schedules, load_standings,
    prepare_games, prepare_conference_standings,
)
from src.backtest import walk_forward_backtest


def summarize(predictions):
    if predictions.empty:
        return {}
    result = {
        "games": int(len(predictions)),
        "spread_mae": float(predictions.margin_error.abs().mean()),
        "mean_home_court_points": float(
            predictions.loc[~predictions.neutral.astype(bool), "estimated_home_court"].mean()
        ) if (~predictions.neutral.astype(bool)).any() else 0.0,
    }
    result["by_venue"] = {}
    for neutral, frame in predictions.groupby("neutral"):
        result["by_venue"]["neutral" if neutral else "home"] = {
            "games": int(len(frame)),
            "spread_mae": float(frame.margin_error.abs().mean()),
            "mean_actual_home_margin": float(frame.actual_margin.mean()),
            "mean_predicted_home_margin": float(frame.pred_margin.mean()),
        }
    season_start = predictions.date.dt.year.where(
        predictions.date.dt.month >= 7, predictions.date.dt.year - 1
    )
    predictions = predictions.assign(
        season=season_start.astype(int).astype(str) + "-" +
        (season_start + 1).astype(int).astype(str).str[-2:]
    )
    result["by_season"] = {
        str(season): {
            "games": int(len(frame)),
            "spread_mae": float(frame.margin_error.abs().mean()),
        }
        for season, frame in predictions.groupby("season")
    }
    return result


def main():
    raw, box_errors = load_team_games()
    schedules, schedule_errors = load_schedules()
    standings_raw, standings_errors = load_standings()
    if raw.empty or standings_raw.empty:
        raise SystemExit("Team-box and Division I standings data are both required.")
    standings = prepare_conference_standings(standings_raw)
    if standings.empty or "team_display_name" not in standings:
        raise SystemExit("Could not derive Division I team names from ESPN standings.")
    d1_names = set(standings.team_display_name.dropna().astype(str).str.strip())
    d1_raw = raw[raw.team.astype(str).str.strip().isin(d1_names)].copy()
    d1_games = prepare_games(d1_raw, schedules)
    max_games = int(os.environ.get("MAX_GAMES", "12000"))
    min_team_games = int(os.environ.get("MIN_TEAM_GAMES", "3"))

    standard, standard_metrics = walk_forward_backtest(
        d1_games, min_team_games=min_team_games, max_games=max_games
    )
    team_hca, team_hca_metrics = walk_forward_backtest(
        d1_games, min_team_games=min_team_games, max_games=max_games,
        team_specific_hca=True
    )
    report = {
        "experiment": "D1-only global HCA versus team-specific HCA",
        "d1_teams_matched": int(d1_raw.team.nunique()),
        "standard_global_hca": summarize(standard),
        "team_specific_hca": summarize(team_hca),
        "standard_metrics": standard_metrics,
        "team_specific_metrics": team_hca_metrics,
        "source_warnings": box_errors + schedule_errors + standings_errors,
        "interpretation": (
            "Diagnostic only. The team-specific estimate is based on prior home-game "
            "residuals from neutral predictions, shrunk toward a national 3-point prior. "
            "No production settings are changed."
        ),
    }
    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)
    (output / "hca_experiment_metrics.json").write_text(
        json.dumps(report, indent=2, default=str)
    )
    if not standard.empty:
        standard.to_csv(output / "hca_global_predictions.csv", index=False)
    if not team_hca.empty:
        team_hca.to_csv(output / "hca_team_specific_predictions.csv", index=False)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
