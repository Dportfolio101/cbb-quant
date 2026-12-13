"""Run local walk-forward evaluation on downloaded source data."""
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_team_games,load_schedules,prepare_games
from src.backtest import walk_forward_backtest
from src.torvik import load_torvik_archive
raw,errors=load_team_games(); schedules,schedule_errors=load_schedules()
if errors or schedule_errors: print("Data warnings:",*(errors+schedule_errors),sep="\n")
games=prepare_games(raw,schedules)
if games.empty: raise SystemExit("No team-box Parquet data found in data/raw.")
max_games=int(os.environ.get("MAX_GAMES","500"))
min_team_games=int(os.environ.get("MIN_TEAM_GAMES","3"))
torvik_archive=load_torvik_archive()
print(f"Loaded {len(torvik_archive):,} dated Torvik team snapshots for leakage-safe historical matching.")
predictions,metrics=walk_forward_backtest(games,min_team_games=min_team_games,max_games=max_games,use_four_factors=False,torvik_archive=torvik_archive)
no_torvik_predictions,no_torvik_metrics=walk_forward_backtest(games,min_team_games=min_team_games,max_games=max_games,use_four_factors=False)
metrics["torvik_comparison"]={
    "with_torvik":metrics.copy(),
    "espn_only":no_torvik_metrics,
    "torvik_matched_forecasts":int(predictions["torvik_model_used"].sum()) if not predictions.empty and "torvik_model_used" in predictions else 0,
}
factor_predictions,factor_metrics=walk_forward_backtest(games,min_team_games=min_team_games,max_games=max_games,use_four_factors=True,torvik_archive=torvik_archive)
venue_adjusted_predictions,venue_adjusted_metrics=walk_forward_backtest(games,min_team_games=min_team_games,max_games=max_games,use_four_factors=False,venue_adjustment_points=3.0,torvik_archive=torvik_archive)
baseline_metrics=dict(metrics)
metrics["venue_adjustment_experiment"]={
    "baseline_unadjusted_ratings":baseline_metrics,
    "neutralized_ratings_3pt_experiment":venue_adjusted_metrics,
    "spread_mae_change":venue_adjusted_metrics.get("spread_mae",float("nan"))-metrics.get("spread_mae",float("nan")),
    "total_mae_change":venue_adjusted_metrics.get("total_mae",float("nan"))-metrics.get("total_mae",float("nan")),
    "win_brier_change":venue_adjusted_metrics.get("home_win_brier",float("nan"))-metrics.get("home_win_brier",float("nan")),
}
if not venue_adjusted_predictions.empty:
    venue_adjusted_predictions.to_csv("data/processed/walk_forward_predictions_venue_adjusted_experiment.csv",index=False)
metrics["four_factor_comparison"]={
    "baseline_without_four_factors":baseline_metrics,
    "experimental_with_four_factors":factor_metrics,
    "spread_mae_change":factor_metrics.get("spread_mae",float("nan"))-metrics.get("spread_mae",float("nan")),
    "total_mae_change":factor_metrics.get("total_mae",float("nan"))-metrics.get("total_mae",float("nan")),
    "win_brier_change":factor_metrics.get("home_win_brier",float("nan"))-metrics.get("home_win_brier",float("nan")),
}
if not factor_predictions.empty:
    factor_predictions.to_csv("data/processed/walk_forward_predictions_four_factor_experiment.csv",index=False)
Path("data/processed").mkdir(parents=True,exist_ok=True)
if not predictions.empty: predictions.to_csv("data/processed/walk_forward_predictions.csv",index=False)
Path("data/processed/backtest_metrics.json").write_text(json.dumps(metrics,indent=2,default=str))
print(json.dumps(metrics,indent=2,default=str))
