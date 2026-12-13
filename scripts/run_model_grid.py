"""Chronological grid search for Torvik blend and four-factor settings.

The first 60% of common, Torvik-covered forecast dates selects candidate
settings. The final 40% is held out. Scoring uses the actual Torvik-blended
prediction columns, never the separate non-Torvik baseline columns.
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_team_games, load_schedules, prepare_games
from src.backtest import walk_forward_backtest
from src.torvik import load_torvik_archive


def score(frame):
    """Score only games where both teams had a dated Torvik snapshot."""
    if frame.empty:
        return {"games": 0, "spread_mae": None, "total_mae": None}
    covered = frame.loc[frame.torvik_model_used.astype(bool)]
    if covered.empty:
        return {"games": 0, "spread_mae": None, "total_mae": None}
    return {
        "games": int(len(covered)),
        "spread_mae": float(covered.torvik_margin_error.abs().mean()),
        "total_mae": float(covered.torvik_total_error.abs().mean()),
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
    if archive.empty:
        raise SystemExit("No dated Torvik archive available; refusing to score fallback-only candidates.")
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
            covered = predictions.loc[predictions.torvik_model_used.astype(bool)].copy()
            if covered.empty:
                print("Candidate has no games with both dated Torvik team ratings; skipped.", flush=True)
                continue
            candidates.append({
                "torvik_weight": weight,
                "four_factors": use_four_factors,
                "predictions": covered,
                "walk_forward_metrics": metrics,
            })

    if not candidates:
        # Missing dated coverage is a data limitation, not a reason to discard
        # the completed baseline backtest. Emit an explicit diagnostic artifact.
        output = {
            "status": "skipped_no_torvik_coverage",
            "method": "No candidate had games with both teams matched to a dated Torvik snapshot strictly before tipoff.",
            "archive_rows": int(len(archive)),
            "archive_teams": int(archive.team.nunique()) if "team" in archive else 0,
            "archive_start": str(archive.date.min()) if "date" in archive else None,
            "archive_end": str(archive.date.max()) if "date" in archive else None,
            "candidate_results": [],
            "warning": "No Torvik or four-factor candidate was evaluated. Do not infer a model improvement or change production defaults. Restore dated, point-in-time Torvik coverage before retrying.",
        }
        Path("data/processed").mkdir(parents=True, exist_ok=True)
        Path("data/processed/model_grid_search.json").write_text(json.dumps(output, indent=2))
        pd.DataFrame([{
            "status": output["status"],
            "archive_rows": output["archive_rows"],
            "archive_teams": output["archive_teams"],
            "archive_start": output["archive_start"],
            "archive_end": output["archive_end"],
        }]).to_csv("data/processed/model_grid_search.csv", index=False)
        print(json.dumps(output, indent=2), flush=True)
        return

    # Compare exactly the same game IDs for every candidate. This prevents
    # differences in archive coverage from influencing model selection.
    common_game_ids = None
    for item in candidates:
        game_ids = set(item["predictions"].game_id.astype(str))
        common_game_ids = game_ids if common_game_ids is None else common_game_ids & game_ids
    common_game_ids = common_game_ids or set()
    if not common_game_ids:
        raise SystemExit("Candidates have no common Torvik-covered games.")

    common_dates = set()
    for item in candidates:
        frame = item["predictions"]
        frame = frame[frame.game_id.astype(str).isin(common_game_ids)]
        common_dates.update(pd.to_datetime(frame.date).unique())
    common_dates = sorted(common_dates)
    if len(common_dates) < 10:
        raise SystemExit(f"Too few common forecast dates for a meaningful split: {len(common_dates)}")

    split_index = max(1, min(len(common_dates) - 1, int(len(common_dates) * 0.60)))
    split_date = pd.Timestamp(common_dates[split_index])
    summary = []
    for item in candidates:
        frame = item["predictions"].copy()
        frame["date"] = pd.to_datetime(frame.date)
        frame = frame[frame.game_id.astype(str).isin(common_game_ids)].copy()
        train = frame[frame.date < split_date]
        holdout = frame[frame.date >= split_date]
        summary.append({
            "torvik_weight": item["torvik_weight"],
            "four_factors": item["four_factors"],
            "train": score(train),
            "holdout": score(holdout),
            "base_model_walk_forward_diagnostics_not_used_for_selection": item["walk_forward_metrics"],
        })

    valid = [x for x in summary if x["train"]["spread_mae"] is not None
             and x["train"]["total_mae"] is not None]
    if not valid:
        raise SystemExit("No candidates had valid Torvik-based tuning scores.")
    best_spread = min(valid, key=lambda x: x["train"]["spread_mae"])
    best_total = min(valid, key=lambda x: x["train"]["total_mae"])
    best_joint = min(valid, key=lambda x: (
        x["train"]["spread_mae"] / max(1e-9, min(z["train"]["spread_mae"] for z in valid))
        + x["train"]["total_mae"] / max(1e-9, min(z["train"]["total_mae"] for z in valid))
    ))

    output = {
        "method": "Torvik-specific prediction errors; identical common game IDs; 60% chronological tuning / 40% untouched holdout",
        "games_per_candidate_cap": max_games,
        "common_games": len(common_game_ids),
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
