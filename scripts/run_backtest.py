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
max_games=int(os.environ.get("MAX_GAMES","1500"))
min_team_games=int(os.environ.get("MIN_TEAM_GAMES","3"))
predictions,metrics=walk_forward_backtest(games,min_team_games=min_team_games,max_games=max_games)
Path("data/processed").mkdir(parents=True,exist_ok=True)
if not predictions.empty: predictions.to_csv("data/processed/walk_forward_predictions.csv",index=False)
Path("data/processed/backtest_metrics.json").write_text(json.dumps(metrics,indent=2,default=str))
print(json.dumps(metrics,indent=2,default=str))
