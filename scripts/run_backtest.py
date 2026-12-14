"""Run local walk-forward evaluation on downloaded source data."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_team_games, load_schedules, prepare_games
from src.backtest import walk_forward_backtest
from src.torvik import load_torvik_archive


def run():
    started = time.time()
    print("Loading historical team and schedule data...", flush=True)
    raw, errors = load_team_games()
    schedules, schedule_errors = load_schedules()
    if errors or schedule_errors:
        print("Data warnings:", *(errors + schedule_errors), sep="\n")
    games = prepare_games(raw, schedules)
    if games.empty:
        raise SystemExit("No team-box Parquet data found in data/raw.")

    torvik_archive = load_torvik_archive()
    max_games = int(os.environ.get("MAX_GAMES", "500"))
    min_team_games = int(os.environ.get("MIN_TEAM_GAMES", "3"))
    print(
        f"Prepared {len(games):,} team-game rows; {games.game_id.nunique():,} unique games; "
        f"{games.date.nunique():,} dates. Testing last {max_games:,} games.",
        flush=True,
    )

    # Baseline and four-factor runs use identical pregame ratings. Reuse those
    # date-specific ratings rather than recalculating them in a second full pass.
    shared_ratings_cache = {}
    print("\n[1/3] Running baseline + Torvik comparison...", flush=True)
    stage = time.time()
    predictions, metrics = walk_forward_backtest(
        games, min_team_games=min_team_games, max_games=max_games,
        use_four_factors=False, torvik_archive=torvik_archive,
        ratings_cache=shared_ratings_cache,
    )
    print(f"Baseline completed in {(time.time() - stage) / 60:.1f} minutes.", flush=True)
    baseline_metrics = dict(metrics)

    print("\n[2/3] Running four-factor experiment (reusing cached ratings)...", flush=True)
    stage = time.time()
    factor_predictions, factor_metrics = walk_forward_backtest(
        games, min_team_games=min_team_games, max_games=max_games,
        use_four_factors=True, ratings_cache=shared_ratings_cache,
    )
    print(f"Four-factor experiment completed in {(time.time() - stage) / 60:.1f} minutes.", flush=True)

    print("\n[3/3] Running venue-neutralized rating experiment...", flush=True)
    stage = time.time()
    venue_adjusted_predictions, venue_adjusted_metrics = walk_forward_backtest(
        games, min_team_games=min_team_games, max_games=max_games,
        use_four_factors=False, venue_adjustment_points=3.0,
    )
    print(f"Venue experiment completed in {(time.time() - stage) / 60:.1f} minutes.", flush=True)

    metrics["venue_adjustment_experiment"] = {
        "baseline_unadjusted_ratings": baseline_metrics,
        "neutralized_ratings_3pt_experiment": venue_adjusted_metrics,
        "spread_mae_change": venue_adjusted_metrics.get("spread_mae", float("nan")) - metrics.get("spread_mae", float("nan")),
        "total_mae_change": venue_adjusted_metrics.get("total_mae", float("nan")) - metrics.get("total_mae", float("nan")),
        "win_brier_change": venue_adjusted_metrics.get("home_win_brier", float("nan")) - metrics.get("home_win_brier", float("nan")),
    }
    metrics["four_factor_comparison"] = {
        "baseline_without_four_factors": baseline_metrics,
        "experimental_with_four_factors": factor_metrics,
        "spread_mae_change": factor_metrics.get("spread_mae", float("nan")) - metrics.get("spread_mae", float("nan")),
        "total_mae_change": factor_metrics.get("total_mae", float("nan")) - metrics.get("total_mae", float("nan")),
        "win_brier_change": factor_metrics.get("home_win_brier", float("nan")) - metrics.get("home_win_brier", float("nan")),
    }

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    if not predictions.empty:
        predictions.to_csv(output_dir / "walk_forward_predictions.csv", index=False)
        predictions.to_csv(output_dir / "walk_forward_predictions_conditional_venue_experiment.csv", index=False)
    if not factor_predictions.empty:
        factor_predictions.to_csv(output_dir / "walk_forward_predictions_four_factor_experiment.csv", index=False)
    if not venue_adjusted_predictions.empty:
        venue_adjusted_predictions.to_csv(output_dir / "walk_forward_predictions_venue_adjusted_experiment.csv", index=False)
    (output_dir / "backtest_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print("\nAll experiments completed in {:.1f} minutes.".format((time.time() - started) / 60), flush=True)
    print(json.dumps(metrics, indent=2, default=str), flush=True)


if __name__ == "__main__":
    run()
