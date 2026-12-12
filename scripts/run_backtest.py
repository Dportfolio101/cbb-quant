"""Run local walk-forward evaluation on downloaded source data."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_team_games, load_schedules, prepare_games
from src.backtest import walk_forward_backtest


def _summary(frame):
    if frame.empty:
        return {"games": 0}
    p = np.clip(frame.home_win_prob.to_numpy(dtype=float), 1e-6, 1 - 1e-6)
    y = frame.home_win.to_numpy(dtype=float)
    return {
        "games": int(len(frame)),
        "date_start": str(frame.date.min().date()),
        "date_end": str(frame.date.max().date()),
        "spread_mae": float(np.abs(frame.pred_margin - frame.actual_margin).mean()),
        "total_mae": float(np.abs(frame.pred_total - frame.actual_total).mean()),
        "home_win_brier": float(np.mean((p - y) ** 2)),
    }


def _paired_comparison(baseline, experiment):
    if baseline.empty or experiment.empty:
        return {"matched_games": 0, "error": "One experiment returned no forecasts."}
    base = baseline.copy()
    test = experiment.copy()
    base["game_id"] = base.game_id.astype(str)
    test["game_id"] = test.game_id.astype(str)
    common = sorted(set(base.game_id) & set(test.game_id))
    if not common:
        return {"matched_games": 0, "error": "No common game IDs across paired forecasts."}
    base = base[base.game_id.isin(common)]
    test = test[test.game_id.isin(common)]
    base_metrics = _summary(base)
    test_metrics = _summary(test)
    return {
        "matched_games": len(common),
        "baseline_on_matched_sample": base_metrics,
        "experiment_on_matched_sample": test_metrics,
        "spread_mae_change": test_metrics["spread_mae"] - base_metrics["spread_mae"],
        "total_mae_change": test_metrics["total_mae"] - base_metrics["total_mae"],
        "win_brier_change": test_metrics["home_win_brier"] - base_metrics["home_win_brier"],
    }


raw, errors = load_team_games()
schedules, schedule_errors = load_schedules()
if errors or schedule_errors:
    print("Data warnings:", *(errors + schedule_errors), sep="\n")
games = prepare_games(raw, schedules)
if games.empty:
    raise SystemExit("No team-box Parquet data found in data/raw.")

max_games = int(os.environ.get("MAX_GAMES", "500"))
experiment_max_games = min(int(os.environ.get("EXPERIMENT_MAX_GAMES", "5000")), max_games)
min_team_games = int(os.environ.get("MIN_TEAM_GAMES", "3"))
if max_games < 1 or experiment_max_games < 1:
    raise SystemExit("MAX_GAMES and EXPERIMENT_MAX_GAMES must be positive.")

# The production baseline gets the full requested history. More expensive
# feature/venue experiments use a recent paired sample so CI does not repeat
# three full five-season walk-forwards. Comparisons are joined on game_id.
predictions, metrics = walk_forward_backtest(
    games, min_team_games=min_team_games, max_games=max_games,
    use_four_factors=False,
)
factor_predictions, factor_metrics = walk_forward_backtest(
    games, min_team_games=min_team_games, max_games=experiment_max_games,
    use_four_factors=True,
)
venue_adjusted_predictions, venue_adjusted_metrics = walk_forward_backtest(
    games, min_team_games=min_team_games, max_games=experiment_max_games,
    use_four_factors=False, venue_adjustment_points=3.0,
)

metrics["experiment_sample_games_requested"] = experiment_max_games
metrics["venue_adjustment_experiment"] = {
    "baseline_unadjusted_ratings": _paired_comparison(predictions, venue_adjusted_predictions)["baseline_on_matched_sample"],
    "neutralized_ratings_3pt_experiment": _paired_comparison(predictions, venue_adjusted_predictions)["experiment_on_matched_sample"],
    **_paired_comparison(predictions, venue_adjusted_predictions),
}
metrics["four_factor_comparison"] = _paired_comparison(predictions, factor_predictions)

Path("data/processed").mkdir(parents=True, exist_ok=True)
if not predictions.empty:
    predictions.to_csv("data/processed/walk_forward_predictions.csv", index=False)
if not factor_predictions.empty:
    factor_predictions.to_csv("data/processed/walk_forward_predictions_four_factor_experiment.csv", index=False)
if not venue_adjusted_predictions.empty:
    venue_adjusted_predictions.to_csv("data/processed/walk_forward_predictions_venue_adjusted_experiment.csv", index=False)
Path("data/processed/backtest_metrics.json").write_text(
    json.dumps(metrics, indent=2, default=str)
)
print(json.dumps(metrics, indent=2, default=str))
