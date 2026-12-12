"""Diagnostic backtest restricted to teams listed in ESPN Division I standings.

This intentionally removes non-Division-I teams and their games from the rating
history, then evaluates only the resulting Division I schedule. It is a separate
experiment, not the production model.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (
    load_team_games, load_schedules, load_standings,
    prepare_games, prepare_conference_standings,
)
from src.backtest import walk_forward_backtest


def main():
    raw, box_errors = load_team_games()
    schedules, schedule_errors = load_schedules()
    standings_raw, standings_errors = load_standings()
    if raw.empty:
        raise SystemExit("No team-box data found.")
    if standings_raw.empty:
        raise SystemExit("No ESPN standings data found; cannot classify Division I teams.")

    standings = prepare_conference_standings(standings_raw)
    name_col = next(
        (c for c in ("team_display_name", "team_name", "team") if c in standings.columns),
        None,
    )
    if name_col is None:
        raise SystemExit(
            "Standings data did not contain a recognized team-name field. "
            f"Available columns: {list(standings.columns)}"
        )

    d1_names = set(standings[name_col].dropna().astype(str).str.strip())
    d1_raw = raw[raw.team.astype(str).str.strip().isin(d1_names)].copy()
    d1_games = prepare_games(d1_raw, schedules)
    max_games = int(os.environ.get("MAX_GAMES", "12000"))
    min_team_games = int(os.environ.get("MIN_TEAM_GAMES", "3"))

    predictions, metrics = walk_forward_backtest(
        d1_games,
        min_team_games=min_team_games,
        max_games=max_games,
        use_four_factors=False,
    )
    metrics["experiment"] = "D1-only ratings and D1-vs-D1 evaluation"
    metrics["d1_team_count_from_standings"] = int(len(d1_names))
    metrics["d1_team_names_matched_in_boxscores"] = int(d1_raw.team.nunique())
    metrics["input_team_box_rows_before_filter"] = int(len(raw))
    metrics["input_team_box_rows_after_filter"] = int(len(d1_raw))
    metrics["source_warnings"] = box_errors + schedule_errors + standings_errors

    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    (out / "d1_only_backtest_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str)
    )
    if not predictions.empty:
        predictions.to_csv(out / "d1_only_walk_forward_predictions.csv", index=False)
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
