"""Fetch free-tier DunkAPI NCAAM closing odds into CSV files.

Example:
  export DUNKAPI_API_KEY="..."
  python scripts/fetch_dunkapi_odds.py --dates-file data/raw/schedules.parquet

The free tier is 500 credits/month. Daily slate requests cost 10 credits,
so the default cap is 50 dates. Existing raw JSON dates are skipped.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dunkapi import fetch_dunkapi_day, normalize_dunkapi_payload


def _read_dates(path: str) -> list[str]:
    file_path = Path(path)
    frame = pd.read_parquet(file_path) if file_path.suffix.lower() in {".parquet", ".pq"} else pd.read_csv(file_path)
    candidates = {str(c).lower(): c for c in frame.columns}
    date_col = next((candidates[c] for c in ("date", "game_date", "start_date") if c in candidates), None)
    if date_col is None:
        raise ValueError("Dates file must contain date, game_date, or start_date.")
    raw = frame[date_col].astype("string").str.strip()
    # Preserve date-only schedule values as calendar dates. Only timestamped
    # values are converted to DunkAPI's US-Eastern date convention.
    date_only = raw.str.fullmatch(r"\\d{4}-\\d{2}-\\d{2}", na=False)
    normalized = raw[date_only].copy()
    timed = pd.to_datetime(raw[~date_only], errors="coerce", utc=True).dropna()
    if not timed.empty:
        normalized = pd.concat([
            normalized,
            timed.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
        ])
    return sorted(normalized.dropna().unique().tolist())


def _append_csv(frame: pd.DataFrame, path: Path, key: str) -> None:
    if frame.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path)
        frame = pd.concat([old, frame], ignore_index=True)
    frame = frame.drop_duplicates(subset=key, keep="last")
    frame.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates-file", help="Schedule CSV/Parquet with distinct game dates.")
    parser.add_argument("--start-date", help="Inclusive YYYY-MM-DD; used without --dates-file.")
    parser.add_argument("--end-date", help="Inclusive YYYY-MM-DD; used without --dates-file.")
    parser.add_argument("--max-days", type=int, default=50, help="Maximum billable daily calls (default 50).")
    parser.add_argument("--credits-per-day", type=int, default=10)
    parser.add_argument("--credit-budget", type=int, default=500)
    parser.add_argument("--output-dir", default="data/raw/market/dunkapi")
    parser.add_argument("--refresh", action="store_true", help="Refetch dates even when raw JSON exists.")
    parser.add_argument("--sleep", type=float, default=0.5)
    args = parser.parse_args()

    api_key = os.environ.get("DUNKAPI_API_KEY")
    if not api_key:
        raise SystemExit("Missing DUNKAPI_API_KEY. Create a free DunkAPI key and set it as an environment variable.")
    if args.max_days < 1 or args.credits_per_day < 1 or args.credit_budget < 1:
        raise SystemExit("Budget and max-days values must be positive.")

    if args.dates_file:
        dates = _read_dates(args.dates_file)
    elif args.start_date and args.end_date:
        dates = pd.date_range(args.start_date, args.end_date, freq="D").strftime("%Y-%m-%d").tolist()
    else:
        raise SystemExit("Provide --dates-file or both --start-date and --end-date.")

    cap = min(args.max_days, args.credit_budget // args.credits_per_day)
    if cap < 1:
        raise SystemExit("Credit budget is below the configured cost of one daily request.")
    out = Path(args.output_dir)
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    games_path = out / "games.csv"
    odds_path = out / "game_odds.csv"

    session = requests.Session()
    calls = 0
    fetched_games = 0
    fetched_books = 0
    skipped_cached = 0
    for day in dates:
        raw_path = raw_dir / f"{day}.json"
        if raw_path.exists() and not args.refresh:
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            games, odds = normalize_dunkapi_payload(payload)
            _append_csv(games, games_path, "game_id")
            _append_csv(odds, odds_path, ["game_id", "bookmaker", "snapshot_type"])
            skipped_cached += 1
            continue
        if calls >= cap:
            break
        payload = fetch_dunkapi_day(session, api_key, day)
        raw_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        games, odds = normalize_dunkapi_payload(payload)
        _append_csv(games, games_path, "game_id")
        _append_csv(odds, odds_path, ["game_id", "bookmaker", "snapshot_type"])
        fetched_games += len(games)
        fetched_books += len(odds)
        calls += 1
        if args.sleep:
            time.sleep(args.sleep)

    print(json.dumps({
        "dates_available": len(dates),
        "daily_calls_made": calls,
        "credits_budgeted": calls * args.credits_per_day,
        "free_monthly_credit_cap": args.credit_budget,
        "games_written_this_run": fetched_games,
        "book_closing_rows_written_this_run": fetched_books,
        "cached_dates_skipped": skipped_cached,
        "games_csv": str(games_path),
        "odds_csv": str(odds_path),
        "next_step": (
            "python scripts/run_market_backtest.py "
            f"--games {games_path} --odds {odds_path}"
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
