"""Chronological grid search for Torvik blend and four-factor settings.

The first 60% of forecast dates selects candidate settings. The final 40% is
held out and reported only after selection. Every individual forecast remains
walk-forward and uses strictly pregame data.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_team_games, load_schedules, prepare_games
from src.backtest import walk_forward_backtest
from src.torvik import load_torvik_archive


def score(frame):
    if frame.empty:
        return {"games": 0, "spread_mae": None, "total_mae": None,
                "calibrated_total_mae": None, "home_win_brier": None}
    y = frame.home_win.to_numpy(dtype=float)
    p = frame.home_win_prob.clip(1e-6, 1 - 1e-6).to_numpy(dtype=float)
    return {
        "games": int(len(frame)),
        "spread_mae": float(frame.margin_error.abs().mean()),
        "total_mae": float(frame.total_error.abs().mean()),
        "calibrated_total_mae": float(frame.calibrated_total_error.abs().mean()),
        "home_win_brier": float(np.mean((p - y) ** 2)),
    }


def main():
    raw, errors = load_team_games()
    schedules, schedule_errors = load_schedules()
    if errors or schedule_errors:
        print("Data warnings:", *(errors + schedule_errors), sep="\\n")
    games = prepare_games(raw, schedules)
    if games.empty:
        raise SystemExit("No real ESPN team-box data available.")
    archive = load_torvik_archive()
    max_games = int(os.environ.get("GRID_MAX_GAMES", "2500"))

    weights = [0.0, 0.10, 0.20, 0.30]
    candidates = []
    for use_four_factors in (False, True):
        for weight in weights:
            print(f"GRID candidate: torvik_weight={weight:.2f}, four_factors={use_four_factors}", flush=True)
            predictions, metrics = walk_forward_backtest(
                games, min_team_games=3, max_games=max_games,
                use_four_factors=use_four_factors,
                torvik_archive=archive, torvik_weight=weight,
            )
            if predictions.empty:
                print("Candidate returned no forecasts:", metrics, flush=True)
                continue
            candidates.append({
                "torvik_weight": weight,
                "four_factors": use_four_factors,
                "predictions": predictions,
                "walk_forward_metrics": metrics,
            })

    if not candidates:
        raise SystemExit("Grid search produced no valid forecasts.")

    # Use the common date intersection so every candidate is judged on the
    # exact same train and holdout games, avoiding coverage-driven selection.
    common_dates = None
    for item in candidates:
        dates = set(pd.to_datetime(item["predictions"].date).unique())
        common_dates = dates if common_dates is None else common_dates & dates
    common_dates = sorted(common_dates or [])
    if len(common_dates) < 10:
        raise SystemExit(f"Too few common forecast dates for a meaningful split: {len(common_dates)}")

    split_index = max(1, min(len(common_dates) - 1, int(len(common_dates) * 0.60)))
    split_date = pd.Timestamp(common_dates[split_index])
    summary = []
    for item in candidates:
        frame = item["predictions"].copy()
        frame["date"] = pd.to_datetime(frame.date)
        frame = frame[frame.date.isin(common_dates)].copy()
        train = frame[frame.date < split_date]
        holdout = frame[frame.date >= split_date]
        summary.append({
            "torvik_weight": item["torvik_weight"],
            "four_factors": item["four_factors"],
            "train": score(train),
            "holdout": score(holdout),
            "full_walk_forward_metrics": item["walk_forward_metrics"],
        })

    # Select independently by spread and total MAE on the tuning period only.
    valid = [x for x in summary if x["train"]["spread_mae"] is not None
             and x["train"]["total_mae"] is not None]
    best_spread = min(valid, key=lambda x: x["train"]["spread_mae"])
    best_total = min(valid, key=lambda x: x["train"]["total_mae"])
    best_joint = min(valid, key=lambda x: (
        x["train"]["spread_mae"] / max(1e-9, min(z["train"]["spread_mae"] for z in valid))
        + x["train"]["total_mae"] / max(1e-9, min(z["train"]["total_mae"] for z in valid))
    ))

    output = {
        "method": "60% chronological tuning / 40% untouched holdout; common dates only",
        "games_per_candidate_cap": max_games,
        "common_dates": len(common_dates),
        "tuning_end_exclusive": str(split_date.date()),
        "holdout_start": str(split_date.date()),
        "candidate_results": summary,
        "selected_on_tuning_only": {
            "best_spread": {k: best_spread[k] for k in ("torvik_weight", "four_factors", "train", "holdout")},
            "best_total": {k: best_total[k] for k in ("torvik_weight", "four_factors", "train", "holdout")},
            "best_joint_normalized_mae": {k: best_joint[k] for k in ("torvik_weight", "four_factors", "train", "holdout")},
        },
        "warning": "Do not change production defaults based on tuning scores. Judge selected candidates on the untouched holdout and then confirm on a later season before deployment. MAE is not betting ROI or closing-line value.",
    }
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/processed/model_grid_search.json").write_text(json.dumps(output, indent=2, default=str))
    pd.DataFrame([{
        "torvik_weight": x["torvik_weight"], "four_factors": x["four_factors"],
        **{f"train_{k}": v for k, v in x["train"].items()},
        **{f"holdout_{k}": v for k, v in x["holdout"].items()},
    } for x in summary]).to_csv("data/processed/model_grid_search.csv", index=False)
    print(json.dumps(output, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
