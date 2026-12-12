"""Download historical CBBD provider lines using the free API allowance.

The API allows 1,000 calls/month on the free tier. This script requests one
calendar month at a time because /lines returns at most 3,000 games per call.
It caches each response so reruns do not spend more calls.
"""
import argparse
import json
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cbbd_lines import normalize_cbbd_lines

API_URL = "https://api.collegebasketballdata.com/lines"


def _month_ranges(season: int):
    """A CBB season ending in season spans October of the prior year to May."""
    start = date(season - 1, 10, 1)
    end = date(season, 5, 1)
    cursor = start
    while cursor < end:
        if cursor.month == 12:
            next_month = date(cursor.year + 1, 1, 1)
        else:
            next_month = date(cursor.year, cursor.month + 1, 1)
        yield cursor, min(next_month, end)
        cursor = next_month


def fetch_month(session, api_key, season, start, end, timeout=30):
    response = session.get(
        API_URL,
        params={
            "season": season,
            "startDateRange": f"{start.isoformat()}T00:00:00Z",
            "endDateRange": f"{end.isoformat()}T00:00:00Z",
        },
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError(f"CBBD response for {season}/{start} is not a JSON array.")
    if len(payload) >= 3000:
        raise RuntimeError(
            f"CBBD returned {len(payload)} games for {season}/{start}; "
            "the 3,000-game response cap may have truncated this window. "
            "Split this month into weekly date ranges before using it."
        )
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-season", type=int, default=2022,
                        help="First season-ending year (2022 means 2021-22).")
    parser.add_argument("--end-season", type=int, default=2027,
                        help="Last season-ending year (2027 means 2026-27).")
    parser.add_argument("--output-dir", default="data/raw/market/cbbd")
    parser.add_argument("--spread-sign", choices=["home", "away"], required=True,
                        help="Required: interpret API spread as home or away handicap after checking a known game.")
    args = parser.parse_args()

    api_key = os.environ.get("CBBD_API_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "Missing CBBD_API_KEY. Request the free key at "
            "https://collegebasketballdata.com/api-tiers and set it in your shell."
        )
    if args.start_season > args.end_season:
        raise SystemExit("--start-season must be <= --end-season.")

    output = Path(args.output_dir)
    raw_dir = output / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    frames = []
    calls = 0
    cached = 0

    for season in range(args.start_season, args.end_season + 1):
        for start, end in _month_ranges(season):
            # Avoid requesting dates beyond today for the active season.
            if start > datetime.now(timezone.utc).date():
                continue
            end_query = min(end, datetime.now(timezone.utc).date())
            if end_query < start:
                continue
            cache_path = raw_dir / f"season_{season}_{start:%Y%m}.json"
            if cache_path.exists():
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                cached += 1
            else:
                payload = fetch_month(session, api_key, season, start, end_query)
                cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                calls += 1
            frame = normalize_cbbd_lines(payload, spread_sign=args.spread_sign)
            if not frame.empty:
                frames.append(frame)

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not combined.empty:
        combined = combined.drop_duplicates(["cbbd_game_id", "provider"], keep="last")
        combined = combined.sort_values(["date", "home", "away", "provider"])
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "cbbd_latest_recorded_lines.csv"
    combined.to_csv(csv_path, index=False)
    metadata = {
        "source": "CollegeBasketballData.com",
        "seasons_requested": [args.start_season, args.end_season],
        "api_calls_made": calls,
        "cached_months_reused": cached,
        "free_monthly_api_allowance": 1000,
        "games_with_lines": int(combined.cbbd_game_id.nunique()) if not combined.empty else 0,
        "provider_rows": int(len(combined)),
        "spread_sign_assumption": args.spread_sign,
        "snapshot_type": "latest_recorded",
        "timestamp_available": False,
        "closing_status": "not explicitly labelled by source; verify before treating as close",
        "csv": str(csv_path),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
