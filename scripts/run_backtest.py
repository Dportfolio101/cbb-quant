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
predictions,metrics=walk_forward_backtest(games,min_team_games=min_team_games,max_games=max_games,use_four_factors=True)
baseline_predictions,baseline_metrics=walk_forward_backtest(games,min_team_games=min_team_games,max_games=max_games,use_four_factors=False)
metrics["four_factor_comparison"]={
    "baseline_without_four_factors":baseline_metrics,
    "upgraded_with_four_factors":{k:v for k,v in metrics.items() if k!="four_factor_comparison"},
    "spread_mae_change":metrics.get("spread_mae",float("nan"))-baseline_metrics.get("spread_mae",float("nan")),
    "total_mae_change":metrics.get("total_mae",float("nan"))-baseline_metrics.get("total_mae",float("nan")),
    "win_brier_change":metrics.get("home_win_brier",float("nan"))-baseline_metrics.get("home_win_brier",float("nan")),
}
if not baseline_predictions.empty:
    baseline_predictions.to_csv("data/processed/walk_forward_predictions_baseline.csv",index=False)
Path("data/processed").mkdir(parents=True,exist_ok=True)
if not predictions.empty: predictions.to_csv("data/processed/walk_forward_predictions.csv",index=False)
Path("data/processed/backtest_metrics.json").write_text(json.dumps(metrics,indent=2,default=str))
print(json.dumps(metrics,indent=2,default=str))
