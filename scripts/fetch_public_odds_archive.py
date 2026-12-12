"""Download the public NCAAM odds archive into the ignored local data folder.

The upstream repository does not publish an explicit license. This downloader
is for local research/evaluation only; do not redistribute the source file.
"""
import argparse
import csv
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen


SOURCE_COMMIT = "b8c207c4a663c7a4378ebd4b6f2a245549f05198"
SOURCE_URL = (
    "https://raw.githubusercontent.com/JDSB123/ncaam-historical-data/"
    + SOURCE_COMMIT
    + "/odds/normalized/odds_consolidated_canonical.csv"
)
REQUIRED = {
    "event_id", "commence_time", "home_team_canonical",
    "away_team_canonical", "bookmaker", "spread", "total", "timestamp",
}


def download_archive(destination: Path, force: bool = False) -> Path:
    destination = Path(destination)
    if destination.exists() and not force:
        print(f"Using existing archive: {destination} ({destination.stat().st_size:,} bytes)")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(SOURCE_URL, headers={"User-Agent": "cbb-quant-research/1.0"})
    temp_path = None
    try:
        with urlopen(request, timeout=90) as response:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="data/raw/market/public_ncaam_odds.csv",
        help="Destination CSV path (default: data/raw/market/public_ncaam_odds.csv)",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing local copy")
    args = parser.parse_args()
    download_archive(Path(args.output), force=args.force)


if __name__ == "__main__":
    main()
