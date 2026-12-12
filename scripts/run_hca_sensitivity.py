"""Sensitivity tests for team-specific HCA shrinkage, recency, and rating venue confounding."""
import json
import os
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_team_games, load_schedules, load_standings, prepare_games, prepare_conference_standings
from src.backtest import walk_forward_backtest


CONFIGS = [
    {"name": "global_current", "team_specific_hca": False, "team_hca_prior_games": 8, "team_hca_half_life_days": 365, "venue_adjustment_points": 0},
    {"name": "team_current", "team_specific_hca": True, "team_hca_prior_games": 8, "team_hca_half_life_days": 365, "venue_adjustment_points": 0},
    {"name": "fast_strong_shrink", "team_specific_hca": True, "team_hca_prior_games": 16, "team_hca_half_life_days": 180, "venue_adjustment_points": 0},
    {"name": "slow_strong_shrink", "team_specific_hca": True, "team_hca_prior_games": 16, "team_hca_half_life_days": 730, "venue_adjustment_points": 0},
    {"name": "fast_light_shrink", "team_specific_hca": True, "team_hca_prior_games": 4, "team_hca_half_life_days": 180, "venue_adjustment_points": 0},
    {"name": "venue_neutralized_ratings", "team_specific_hca": True, "team_hca_prior_games": 8, "team_hca_half_life_days": 365, "venue_adjustment_points": 3.0},
    {"name": "venue_specific_hca", "venue_specific_hca": True, "venue_hca_prior_games": 30, "venue_hca_half_life_days": 730, "venue_adjustment_points": 0},
]


def summarize(frame):
    if frame.empty:
        return {"games": 0}
    out = {"games": int(len(frame)), "spread_mae": float(frame.margin_error.abs().mean()),
           "spread_bias_actual_minus_predicted": float((frame.actual_margin-frame.pred_margin).mean())}
    for neutral, label in [(False, "home"), (True, "neutral")]:
        part = frame[frame.neutral.astype(bool) == neutral]
        out[label] = {"games": int(len(part)),
                      "spread_mae": float(part.margin_error.abs().mean()) if len(part) else None,
                      "bias": float((part.actual_margin-part.pred_margin).mean()) if len(part) else None}
    season_start = frame.date.dt.year.where(frame.date.dt.month >= 7, frame.date.dt.year - 1)
    season = season_start.astype(int).astype(str) + "-" + (season_start+1).astype(int).astype(str).str[-2:]
    out["by_season"] = {
        str(k): {"games": int(len(v)), "spread_mae": float(v.margin_error.abs().mean())}
        for k, v in frame.assign(season=season).groupby("season")
    }
    return out


def main():
    raw, box_errors = load_team_games()
    schedules, schedule_errors = load_schedules()
    standings_raw, standings_errors = load_standings()
    if raw.empty or standings_raw.empty:
        raise SystemExit("Team-box and Division I standings data are required.")
    standings = prepare_conference_standings(standings_raw)
    d1_names = set(standings.team_display_name.dropna().astype(str).str.strip())
    d1_raw = raw[raw.team.astype(str).str.strip().isin(d1_names)].copy()
    games = prepare_games(d1_raw, schedules)
    max_games = int(os.environ.get("HCA_SENSITIVITY_MAX_GAMES", "6000"))
    min_team_games = int(os.environ.get("MIN_TEAM_GAMES", "3"))
    venue_coverage = {
        "schedule_rows": int(len(schedules)),
        "rows_with_venue_id": int(schedules.venue_id.notna().sum()) if "venue_id" in schedules else 0,
        "unique_venue_ids": int(schedules.venue_id.nunique()) if "venue_id" in schedules else 0,
        "d1_box_game_ids": int(d1_raw.game_id.nunique()),
        "d1_game_ids_with_venue": int(d1_raw.loc[d1_raw.game_id.isin(schedules.loc[schedules.venue_id.notna(), "game_id"]), "game_id"].nunique()) if "venue_id" in schedules else 0,
    }

    results = {}
    predictions = {}
    for config in CONFIGS:
        kwargs = {k: v for k, v in config.items() if k != "name"}
        frame, metrics = walk_forward_backtest(
            games, min_team_games=min_team_games, max_games=max_games, **kwargs
        )
        predictions[config["name"]] = frame
        results[config["name"]] = {
            "settings": config,
            "summary": summarize(frame),
            "backtest_metrics": metrics,
        }
        print(f"Completed {config['name']}: {len(frame)} games; "
              f"Spread MAE={results[config['name']]['summary'].get('spread_mae')}", flush=True)

    base = predictions["global_current"]
    paired = {}
    for name, frame in predictions.items():
        joined = base[["game_id", "margin_error", "neutral", "date"]].merge(
            frame[["game_id", "margin_error"]], on="game_id", suffixes=("_global", "_candidate"),
            validate="one_to_one"
        )
        delta = joined.margin_error_candidate.abs().to_numpy() - joined.margin_error_global.abs().to_numpy()
        rng = np.random.default_rng(20261212)
        if len(delta):
            boot = np.array([rng.choice(delta, size=len(delta), replace=True).mean()
                             for _ in range(2000)])
            ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
        else:
            ci = [None, None]
        segments = {}
        for neutral, label in [(False, "home"), (True, "neutral")]:
            part = joined[joined.neutral == neutral]
            segments[label] = {
                "paired_games": int(len(part)),
                "global_mae": float(part.margin_error_global.abs().mean()) if len(part) else None,
                "candidate_mae": float(part.margin_error_candidate.abs().mean()) if len(part) else None,
                "mae_change_candidate_minus_global": float(
                    part.margin_error_candidate.abs().mean()-part.margin_error_global.abs().mean()
                ) if len(part) else None,
            }
        paired[name] = {
            "paired_games": int(len(joined)),
            "global_mae_on_paired": float(joined.margin_error_global.abs().mean()) if len(joined) else None,
            "candidate_mae_on_paired": float(joined.margin_error_candidate.abs().mean()) if len(joined) else None,
            "mae_change_candidate_minus_global": float(delta.mean()) if len(delta) else None,
            "paired_bootstrap_95pct_ci_for_mae_change": ci,
            "by_venue_type": segments,
        }

    report = {
        "experiment": "Team-specific HCA sensitivity: shrinkage, recency, and venue-neutralized ratings",
        "d1_teams_matched": int(d1_raw.team.nunique()),
        "max_games": max_games,
        "venue_metadata_coverage": venue_coverage,
        "results": results,
        "paired_comparisons_vs_global_current": paired,
        "source_warnings": box_errors + schedule_errors + standings_errors,
        "caveats": [
            "Chronological diagnostics only; not ROI or evidence of a betting edge.",
            "The venue-neutralized ratings variant subtracts a fixed 3-point home/away scoring adjustment before ratings are built. It is a confounding diagnostic, not a claim that every venue is worth 3 points.",
            "Venue-specific estimates are hierarchical residual estimates by ESPN venue_id, but may still confound arena effects with the resident home team. Missing venue IDs shrink to the global prior.",
            "Parameter selection on these same seasons can overfit. Any selected setting must be frozen and evaluated on a later untouched season or date window."
        ]
    }
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    (out / "hca_sensitivity_metrics.json").write_text(json.dumps(report, indent=2, default=str))
    for name, frame in predictions.items():
        if not frame.empty:
            frame.to_csv(out / f"hca_sensitivity_{name}.csv", index=False)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
