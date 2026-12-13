"""Free, date-stamped Bart Torvik T-Rank archive ingestion.

The upstream archive contains daily snapshots (2014-15 onward). We only ever
select snapshots strictly earlier than the requested prediction date.
"""
from pathlib import Path
import re
import pandas as pd
import requests

RAW_DIR = Path("data/raw")
BASE_URL = "https://raw.githubusercontent.com/andreweatherman/toRvik-data/main/ratings/archive/by_year/full_{year}.csv"
CURRENT_URL = "https://barttorvik.com/{year}_team_results.csv"
USER_AGENT = "Mozilla/5.0 (compatible; CBBQuant/1.0)"


def download_torvik_archives(start_year=2015, end_year=None, data_dir=RAW_DIR, session=None):
    """Download missing season archive CSVs; season year is its ending year."""
    end_year = int(end_year or pd.Timestamp.utcnow().year + 1)
    dest = Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    client = session or requests.Session()
    downloaded, missing = [], []
    for year in range(int(start_year), end_year + 1):
        path = dest / f"torvik_archive_{year}.csv"
        if path.exists() and path.stat().st_size > 0:
            continue
        response = client.get(BASE_URL.format(year=year), timeout=90)
        if response.status_code == 404:
            missing.append(year)
            continue
        response.raise_for_status()
        if not response.content:
            missing.append(year)
            continue
        path.write_bytes(response.content)
        downloaded.append(path.name)
    return downloaded, missing


def _normalize_archive(frame):
    data = frame.copy()
    data.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
                    for c in data.columns]
    aliases = {
        "team": ("team", "team_name"),
        "date": ("date", "archive_date"),
        "barthag": ("barthag", "bar_thag"),
        "adj_o": ("adj_o", "adjo", "adj_oe"),
        "adj_d": ("adj_d", "adjd", "adj_de"),
        "tempo": ("adj_tempo", "adj_t", "adjt", "tempo"),
        "rank": ("rank", "rk", "barthag_rk"),
        "wab": ("wab",),
    }
    rename = {}
    for target, options in aliases.items():
        source = next((name for name in options if name in data.columns), None)
        if source:
            rename[source] = target
    data = data.rename(columns=rename)
    required = {"team", "date", "adj_o", "adj_d", "tempo"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError("Torvik archive missing required columns: " + ", ".join(sorted(missing)))
    data["team"] = data["team"].astype("string").str.strip()
    data["date"] = pd.to_datetime(data["date"], errors="coerce", utc=True).dt.tz_convert(None)
    for col in ("adj_o", "adj_d", "tempo", "barthag", "rank", "wab"):
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["team", "date", "adj_o", "adj_d", "tempo"])
    return data


def load_torvik_archive(data_dir=RAW_DIR):
    """Load all locally cached date-specific Torvik snapshots."""
    frames = []
    for path in sorted(Path(data_dir).glob("torvik_archive_*.csv")):
        try:
            frames.append(_normalize_archive(pd.read_csv(path)))
        except Exception as exc:
            raise ValueError(f"Could not read {path.name}: {exc}") from exc
    if not frames:
        return pd.DataFrame()
    return (pd.concat(frames, ignore_index=True)
            .drop_duplicates(["date", "team"], keep="last")
            .sort_values(["date", "team"]).reset_index(drop=True))


def torvik_ratings_as_of(archive, as_of):
    """Return the latest available T-Rank snapshot strictly before as_of."""
    if archive.empty:
        return pd.DataFrame()
    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert(None)
    eligible = archive.loc[archive.date < cutoff]
    if eligible.empty:
        return pd.DataFrame()
    snapshot_date = eligible.date.max()
    result = eligible.loc[eligible.date == snapshot_date].copy()
    result = result.rename(columns={
        "adj_o": "torvik_adj_o", "adj_d": "torvik_adj_d",
        "tempo": "torvik_tempo", "barthag": "torvik_barthag",
        "rank": "torvik_rank", "wab": "torvik_wab",
    })
    result["torvik_snapshot_date"] = snapshot_date
    keep = ["team", "torvik_adj_o", "torvik_adj_d", "torvik_tempo",
            "torvik_snapshot_date"]
    keep += [c for c in ("torvik_barthag", "torvik_rank", "torvik_wab") if c in result]
    return result[keep].reset_index(drop=True)



def download_current_torvik_ratings(year, data_dir=RAW_DIR, session=None):
    """Download the current public T-Rank season table (not a historical snapshot)."""
    dest = Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"torvik_current_{int(year)}.csv"
    if path.exists() and path.stat().st_size > 0:
        return path.name
    client = session or requests.Session()
    response = client.get(CURRENT_URL.format(year=int(year)),
                          headers={"User-Agent": USER_AGENT}, timeout=60)
    response.raise_for_status()
    if not response.content:
        raise ValueError("Torvik returned an empty current-ratings file.")
    path.write_bytes(response.content)
    return path.name


def load_current_torvik_ratings(year, data_dir=RAW_DIR):
    """Load cached current-season ratings; never use these for historical backtests."""
    path = Path(data_dir) / f"torvik_current_{int(year)}.csv"
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    data = pd.read_csv(path)
    data.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
                    for c in data.columns]
    aliases = {
        "team": ("team", "team_name"),
        "barthag": ("barthag", "qual_barthag"),
        "adj_o": ("adj_o", "qual_o", "adjo", "adj_oe"),
        "adj_d": ("adj_d", "qual_d", "adjd", "adj_de"),
        "tempo": ("adj_tempo", "adj_t", "adjt", "tempo"),
        "rank": ("rank", "rk", "barthag_rk"),
        "wab": ("wab",),
    }
    rename = {}
    for target, options in aliases.items():
        source = next((name for name in options if name in data.columns), None)
        if source:
            rename[source] = target
    data = data.rename(columns=rename)
    if not {"team", "adj_o", "adj_d"}.issubset(data.columns):
        raise ValueError("Current Torvik file is missing team, adjusted offense, or adjusted defense.")
    data["team"] = data["team"].astype("string").str.strip()
    for col in ("adj_o", "adj_d", "tempo", "barthag", "rank", "wab"):
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data.dropna(subset=["team", "adj_o", "adj_d"]).reset_index(drop=True)
