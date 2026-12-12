"""Compare walk-forward CBB forecasts with historical sportsbook market lines.

Examples:
  python scripts/run_market_backtest.py --archive data/raw/market/public_ncaam_odds.csv
  python scripts/run_market_backtest.py --games path/to/games.parquet --odds path/to/game_odds.parquet
  python scripts/run_market_backtest.py --cbbd-lines data/raw/market/cbbd/cbbd_latest_recorded_lines.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.market_backtest import load_sportsdatahq_closes, compare_to_closing_market
from src.public_odds_archive import load_public_odds_archive, load_public_team_aliases


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", help="Public canonical NCAAM odds CSV")
    source.add_argument("--games", help="SportsDataHQ games CSV or Parquet")
    source.add_argument("--cbbd-lines", help="CBBD latest-recorded provider lines CSV")
    parser.add_argument("--odds", help="SportsDataHQ game_odds CSV or Parquet (required with --games)")
    parser.add_argument("--team-aliases", default="data/raw/market/public_team_aliases.json",
                        help="Team-alias JSON used with --archive")
    parser.add_argument("--forecasts", default="data/processed/walk_forward_predictions.csv")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()
    if args.games and not args.odds:
        parser.error("--odds is required when using --games")
    if args.odds and not args.games:
        parser.error("--odds can only be used with --games")

    forecasts_path = Path(args.forecasts)
    if not forecasts_path.exists():
        raise SystemExit(
            f"Forecast file not found: {forecasts_path}. Run scripts/run_backtest.py first."
        )
    forecasts = pd.read_csv(forecasts_path)
    team_aliases = None
    if args.archive:
        market_rows = load_public_odds_archive(args.archive)
        aliases_path = Path(args.team_aliases)
        if aliases_path.exists():
            team_aliases = load_public_team_aliases(args.archive, aliases_path)
        else:
            print(
                f"WARNING: team alias map not found at {aliases_path}; "
                "matching exact normalized names only."
            )
    elif args.cbbd_lines:
        market_rows = pd.read_csv(args.cbbd_lines)
        print(
            "WARNING: CBBD lines have no quote timestamp or explicit closing flag; "
            "the comparison is an unverified latest-recorded market benchmark."
        )
    else:
        market_rows = load_sportsdatahq_closes(args.games, args.odds)

    matched, metrics = compare_to_closing_market(
        forecasts, market_rows, team_aliases=team_aliases
    )
    if team_aliases is not None:
        metrics["team_alias_map_size"] = len(team_aliases)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    market_rows.to_parquet(out / "timestamped_market_quotes.parquet", index=False)
    matched.to_csv(out / "market_matched_forecasts.csv", index=False)
    (out / "market_comparison_metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str)
    )
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
