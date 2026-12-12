"""Download the public NCAAM odds archive and its team-name crosswalk.

The upstream repository does not publish an explicit license. These files
are for local research/evaluation only; do not redistribute the source data.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen


SOURCE_COMMIT = "b8c207c4a663c7a4378ebd4b6f2a245549f05198"
SOURCE_ROOT = (
    "https://raw.githubusercontent.com/JDSB123/ncaam-historical-data/"
    + SOURCE_COMMIT
    + "/"
)
SOURCE_URL = SOURCE_ROOT + "odds/normalized/odds_consolidated_canonical.csv"
ALIAS_URL = SOURCE_ROOT + "backtest_datasets/team_aliases_db.json"
REQUIRED = {
    "event_id", "commence_time", "home_team_canonical",
    "away_team_canonical", "bookmaker", "spread", "total", "timestamp",
}


def _request(url):
    return Request(url, headers={"User-Agent": "cbb-quant-research/1.0"})


def download_archive(destination: Path, force: bool = False) -> Path:
    destination = Path(destination)
    if destination.exists() and not force:
        print(f"Using existing archive: {destination} ({destination.stat().st_size:,} bytes)")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with urlopen(_request(SOURCE_URL), timeout=90) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=destination.parent, delete=False
            ) as temp:
                temp_path = Path(temp.name)
                first_chunk = response.read(1024 * 1024)
                if not first_chunk.startswith(b"event_id,commence_time,"):
                    raise ValueError("Downloaded file does not have the expected CSV header.")
                temp.write(first_chunk)
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    temp.write(chunk)
        if temp_path.stat().st_size < 1_000_000:
            raise ValueError("Downloaded archive is unexpectedly small; refusing to keep it.")
        with temp_path.open("r", encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle))
        missing = REQUIRED - set(header)
        if missing:
            raise ValueError("Downloaded CSV is missing required columns: " + ", ".join(sorted(missing)))
        os.replace(temp_path, destination)
        temp_path = None
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()

    print(f"Downloaded {destination.stat().st_size:,} bytes to {destination}")
    print(f"Source commit: {SOURCE_COMMIT}")
    return destination


def download_team_aliases(destination: Path, force: bool = False) -> Path:
    destination = Path(destination)
    if destination.exists() and not force:
        print(f"Using existing team aliases: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with urlopen(_request(ALIAS_URL), timeout=45) as response:
            payload = response.read()
        parsed = json.loads(payload.decode("utf-8"))
        if not isinstance(parsed, dict) or len(parsed) < 100:
            raise ValueError("Downloaded team alias map is unexpectedly small or malformed.")
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=destination.parent, delete=False
        ) as temp:
            temp_path = Path(temp.name)
            temp.write(payload)
        os.replace(temp_path, destination)
        temp_path = None
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
    print(f"Downloaded {len(parsed):,} team aliases to {destination}")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="data/raw/market/public_ncaam_odds.csv",
        help="Destination odds CSV path",
    )
    parser.add_argument(
        "--aliases-output",
        default="data/raw/market/public_team_aliases.json",
        help="Destination team-alias JSON path",
    )
    parser.add_argument("--force", action="store_true", help="Replace existing local copies")
    args = parser.parse_args()
    download_archive(Path(args.output), force=args.force)
    download_team_aliases(Path(args.aliases_output), force=args.force)


if __name__ == "__main__":
    main()
