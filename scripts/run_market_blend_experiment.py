"""Run leakage-safe expanding-season model/market blend experiment."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.market_blend import run_expanding_market_blend
from src.market_backtest import compare_to_closing_market
from src.public_odds_archive import load_public_odds_archive, load_public_team_aliases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default="data/raw/market/public_ncaam_odds.csv")
    parser.add_argument("--team-aliases", default="data/raw/market/public_team_aliases.json")
    parser.add_argument("--forecasts", default="data/processed/walk_forward_predictions.csv")
    parser.add_argument("--output-dir", default="data/processed/market_blend")
    parser.add_argument("--min-train-games", type=int, default=500)
    parser.add_argument("--weight-step", type=float, default=0.025)
    args = parser.parse_args()

    forecasts_path, archive_path = Path(args.forecasts), Path(args.archive)
    if not forecasts_path.exists() or not archive_path.exists():
        raise SystemExit("Forecast or public odds archive missing; run prior workflow steps first.")
    forecasts = __import__("pandas").read_csv(forecasts_path)
    markets = load_public_odds_archive(archive_path)
    aliases_path = Path(args.team_aliases)
    aliases = load_public_team_aliases(archive_path, aliases_path) if aliases_path.exists() else None
    matched, market_metrics = compare_to_closing_market(forecasts, markets, team_aliases=aliases)
    adjusted, metrics = run_expanding_market_blend(
        matched, min_train_games=args.min_train_games, weight_step=args.weight_step
    )
    metrics["market_source_context"] = {
        "source": market_metrics.get("market_source"),
        "snapshot_type": market_metrics.get("market_snapshot_type"),
        "matched_games_before_expanding_split": market_metrics.get("matched_games"),
        "timestamp_start_utc": market_metrics.get("market_timestamp_start_utc"),
        "timestamp_end_utc": market_metrics.get("market_timestamp_end_utc"),
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    adjusted.to_csv(output / "market_blend_out_of_sample.csv", index=False)
    (output / "market_blend_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
