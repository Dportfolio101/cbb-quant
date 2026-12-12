"""Run local walk-forward evaluation on downloaded source data."""
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_team_games,load_schedules,prepare_games
from src.backtest import walk_forward_backtest
raw,errors=load_team_games(); schedules,schedule_errors=load_schedules()
if errors or schedule_errors: print("Data warnings:",*(errors+schedule_errors),sep="\n")
games=prepare_games(raw,schedules)
if games.empty: raise SystemExit("No team-box Parquet data found in data/raw.")
max_games=int(os.environ.get("MAX_GAMES","500"))
min_team_games=int(os.environ.get("MIN_TEAM_GAMES","3"))
predictions,metrics=walk_forward_backtest(games,min_team_games=min_team_games,max_games=max_games,use_four_factors=False)
baseline_metrics=dict(metrics)
factor_predictions,factor_metrics=walk_forward_backtest(games,min_team_games=min_team_games,max_games=max_games,use_four_factors=True)
venue_adjusted_predictions,venue_adjusted_metrics=walk_forward_backtest(games,min_team_games=min_team_games,max_games=max_games,use_four_factors=False,venue_adjustment_points=3.0)

team_hca_predictions,team_hca_metrics=walk_forward_backtest(
    games,min_team_games=min_team_games,max_games=max_games,
    use_four_factors=False,team_specific_hca=True
)
metrics["team_specific_hca_comparison"]={
    "global_hca_baseline":baseline_metrics,
    "team_specific_hca":team_hca_metrics,
    "spread_mae_change":team_hca_metrics.get("spread_mae",float("nan"))-baseline_metrics.get("spread_mae",float("nan")),
    "total_mae_change":team_hca_metrics.get("total_mae",float("nan"))-baseline_metrics.get("total_mae",float("nan")),
    "win_brier_change":team_hca_metrics.get("home_win_brier",float("nan"))-baseline_metrics.get("home_win_brier",float("nan")),
    "mean_hca_change":team_hca_metrics.get("mean_estimated_home_court",float("nan"))-baseline_metrics.get("mean_estimated_home_court",float("nan")),
}
if not team_hca_predictions.empty:
    team_hca_predictions.to_csv("data/processed/walk_forward_predictions_team_hca_experiment.csv",index=False)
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
