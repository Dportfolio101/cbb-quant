"""Run a local walk-forward evaluation over downloaded SportsDataverse seasons."""
import json
from pathlib import Path
from src.data import load_team_games, prepare_games
from src.backtest import walk_forward_backtest

raw, errors = load_team_games()
if errors:
    print("Data warnings:", *errors, sep="\n")
games = prepare_games(raw)
if games.empty:
    raise SystemExit("No parquet data found in data/raw. Run the dashboard data download first.")
predictions, metrics = walk_forward_backtest(games, min_team_games=3)
Path("data/processed").mkdir(parents=True, exist_ok=True)
if not predictions.empty:
    predictions.to_csv("data/processed/walk_forward_predictions.csv", index=False)
Path("data/processed/backtest_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
print(json.dumps(metrics, indent=2, default=str))
