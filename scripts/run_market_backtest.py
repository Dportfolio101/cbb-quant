"""Compare walk-forward CBB forecasts with timestamped SportsDataHQ closing lines.

Usage:
  python scripts/run_market_backtest.py --games path/to/games.parquet --odds path/to/game_odds.parquet
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.market_backtest import load_sportsdatahq_closes, compare_to_closing_market


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--games",required=True,help="SportsDataHQ games CSV or Parquet")
    parser.add_argument("--odds",required=True,help="SportsDataHQ game_odds CSV or Parquet")
    parser.add_argument("--forecasts",default="data/processed/walk_forward_predictions.csv")
    parser.add_argument("--output-dir",default="data/processed")
    args=parser.parse_args()
    forecasts_path=Path(args.forecasts)
    if not forecasts_path.exists():
        raise SystemExit(f"Forecast file not found: {forecasts_path}. Run scripts/run_backtest.py first.")
    forecasts=pd.read_csv(forecasts_path)
    closes=load_sportsdatahq_closes(args.games,args.odds)
    matched,metrics=compare_to_closing_market(forecasts,closes)
    out=Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    closes.to_parquet(out/"timestamped_market_closes.parquet",index=False)
    matched.to_csv(out/"market_matched_forecasts.csv",index=False)
    (out/"market_comparison_metrics.json").write_text(json.dumps(metrics,indent=2,default=str))
    print(json.dumps(metrics,indent=2,default=str))


if __name__=="__main__":
    main()
