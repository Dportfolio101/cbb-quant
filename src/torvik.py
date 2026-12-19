"""Free, date-stamped Bart Torvik T-Rank archive ingestion.

The upstream archive contains daily snapshots (2014-15 onward). We only ever
select snapshots strictly earlier than the requested prediction date.
"""
from pathlib import Path
import io
import re
import pandas as pd
import requests
import os
from src.data import canonical_school_name

RAW_DIR = Path("data/raw")
BASE_URL = "https://raw.githubusercontent.com/andreweatherman/toRvik-data/main/ratings/archive/by_year/full_{year}.csv"
ARCHIVE_TREE_URL = "https://api.github.com/repos/andreweatherman/toRvik-data/git/trees/main?recursive=1"
ARCHIVE_RAW_BASE = "https://raw.githubusercontent.com/andreweatherman/toRvik-data/main/ratings/archive/by_date/"
USER_AGENT = "Mozilla/5.0 (compatible; CBBQuant/1.0)"
PUBLIC_MIRROR = "https://basketball-data.billmill.org/ncaam"
FIRST_DAILY_SEASON = 2010
CBBDATA_ARCHIVE_URL = "https://www.cbbdata.com/api/torvik/ratings/archive"


def download_cbbdata_torvik_archive(api_key=None, data_dir=RAW_DIR, session=None):
    """Download the authenticated CBBData daily T-Rank archive as parquet."""
    key = api_key or os.environ.get("CBD_API_KEY") or os.environ.get("CBDATA_API_KEY")
    if not key:
        return None, "CBBData skipped: set CBD_API_KEY in server secrets."
    client = session or requests.Session()
    response = client.get(
        CBBDATA_ARCHIVE_URL,
        params={"return_all": "true", "key": key},
        headers={"User-Agent": USER_AGENT},
        timeout=180,
    )
    response.raise_for_status()
    if not response.content:
        raise ValueError("CBBData returned an empty Torvik archive.")
    frame = pd.read_parquet(io.BytesIO(response.content))
    normalized = _normalize_archive(frame)
    if normalized.empty:
        raise ValueError("CBBData Torvik archive contained no valid dated ratings.")
    latest = normalized.loc[normalized.date == normalized.date.max()]
    if latest.team.nunique() < 300:
        raise ValueError(
            f"CBBData latest snapshot has only {latest.team.nunique()} teams; refusing to replace cache."
        )
    dest = Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "cbbdata_torvik_archive.parquet"
    temp_path = path.with_suffix(".parquet.tmp")
    normalized.to_parquet(temp_path, index=False)
    temp_path.replace(path)
    return normalized, f"CBBData archive refreshed: {len(normalized):,} rows, {normalized.date.min():%Y-%m-%d} to {normalized.date.max():%Y-%m-%d}."




def _mirror_parquet(dataset, season, session):
    """Fetch one public parquet partition from the community-maintained mirror."""
    url = f"{PUBLIC_MIRROR}/{dataset}/season={int(season)}/data.parquet"
    response = session.get(url, headers={"User-Agent": USER_AGENT}, timeout=90)
    response.raise_for_status()
    if not response.content:
        raise ValueError(f"Empty parquet response from {url}")
    return pd.read_parquet(io.BytesIO(response.content))


def download_torvik_archives(start_year=2015, end_year=2027, data_dir=RAW_DIR,
                              session=None, weekly=False):
    """Download date-stamped Torvik daily ratings from the public parquet mirror.

    Historical seasons are downloaded once. The current season is refreshed
    each time this function runs (the caller limits runs to once per day).
    The old GitHub CSV archive remains a fallback for historical seasons.
    """
    start_year = max(FIRST_DAILY_SEASON, int(start_year))
    end_year = int(end_year or pd.Timestamp.utcnow().year + 1)
    dest = Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    client = session or requests.Session()
    current_season = int(pd.Timestamp.now(tz="UTC").year + (pd.Timestamp.now(tz="UTC").month >= 7))
    downloaded, missing = [], []
    for season in range(start_year, end_year + 1):
        local_path = dest / f"torvik_daily_{season}.parquet"
        if local_path.exists() and local_path.stat().st_size > 0 and season != current_season:
            continue
        try:
            frame = _mirror_parquet("torvik/torvik_ratings_daily", season, client)
            normalized = _normalize_archive(frame)
            if normalized.empty or normalized.team.nunique() < 300:
                raise ValueError(f"Season {season} returned fewer than 300 Division I teams.")
            temp_path = local_path.with_suffix(".parquet.tmp")
            frame.to_parquet(temp_path, index=False)
            temp_path.replace(local_path)
            downloaded.append(local_path.name)
        except Exception as exc:
            if local_path.exists() and local_path.stat().st_size > 0:
                continue
            missing.append(f"{season}: {type(exc).__name__}: {exc}")
    return downloaded, missing


def download_current_torvik_ratings(year, data_dir=RAW_DIR, session=None):
    """Automatically download current-season T-Rank ratings from the public mirror."""
    client = session or requests.Session()
    frame = _mirror_parquet("torvik/torvik_team_results", int(year), client)
    normalized = normalize_current_torvik_frame(frame)
    if len(normalized) < 300:
        raise ValueError(f"Current Torvik feed returned only {len(normalized)} teams.")
    dest = Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"torvik_current_{int(year)}.csv"
    temp_path = path.with_suffix(".csv.tmp")
    normalized.to_csv(temp_path, index=False)
    temp_path.replace(path)
    return normalized

def _normalize_archive(frame, snapshot_date=None):
    data = frame.copy()
    data.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
                    for c in data.columns]
    aliases = {
        "team": ("team", "team_name"),
        "date": ("date", "archive_date"),
        "barthag": ("barthag", "bar_thag"),
        "adj_o": ("adj_o", "adjo", "adj_oe"),
        "adj_d": ("adj_d", "adjd", "adj_de"),
        "tempo": ("adj_tempo", "adj_t", "adjt", "tempo", "adjusted_tempo"),
        "rank": ("rank", "rk", "barthag_rk", "t_rank"),
        "wab": ("wab",),
    }
    rename = {}
    for target, options in aliases.items():
        source = next((name for name in options if name in data.columns), None)
        if source:
            rename[source] = target
    data = data.rename(columns=rename)
    if "date" not in data.columns and snapshot_date is not None:
        data["date"] = snapshot_date
    # The public dated archive has adjusted offense/defense but does not
    # consistently publish adjusted tempo. Tempo is optional; missing values
    # must not invalidate an otherwise useful historical efficiency snapshot.
    if "tempo" not in data.columns:
        data["tempo"] = pd.NA
    required = {"team", "date", "adj_o", "adj_d"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError("Torvik archive missing required columns: " + ", ".join(sorted(missing)))
    data["team"] = data["team"].astype("string").str.strip().map(canonical_school_name).map(canonical_school_name)
    data["date"] = pd.to_datetime(data["date"], errors="coerce", utc=True).dt.tz_convert(None)
    for col in ("adj_o", "adj_d", "tempo", "barthag", "rank", "wab"):
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data.dropna(subset=["team", "date", "adj_o", "adj_d"])


def load_torvik_archive(data_dir=RAW_DIR):
    """Load cached daily Torvik ratings, preferring full parquet season partitions."""
    frames = []
    for path in sorted(Path(data_dir).glob("torvik_daily_*.parquet")):
        try:
            frames.append(_normalize_archive(pd.read_parquet(path)))
        except Exception as exc:
            raise ValueError(f"Could not read {path.name}: {exc}") from exc
    for path in sorted(Path(data_dir).glob("torvik_archive_*.csv")):
        match = re.fullmatch(r"torvik_archive_(\d{8})", path.stem)
        if not match:
            continue
        snapshot_date = pd.to_datetime(match.group(1), format="%Y%m%d")
        try:
            frames.append(_normalize_archive(pd.read_csv(path), snapshot_date))
        except Exception as exc:
            raise ValueError(f"Could not read {path.name}: {exc}") from exc
    cbbdata_path = Path(data_dir) / "cbbdata_torvik_archive.parquet"
    if cbbdata_path.exists() and cbbdata_path.stat().st_size > 0:
        try:
            frames.append(_normalize_archive(pd.read_parquet(cbbdata_path)))
        except Exception as exc:
            raise ValueError(f"Could not read {cbbdata_path.name}: {exc}") from exc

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



def normalize_current_torvik_frame(frame):
    """Normalize an uploaded or cached current-season Torvik team-results CSV."""
    data = frame.copy()
    data.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
                    for c in data.columns]
    aliases = {
        "team": ("team", "team_name"),
        "barthag": ("barthag", "qual_barthag"),
        "adj_o": ("adj_o", "qual_o", "adjo", "adjoe", "adj_oe", "adjusted_offensive_efficiency"),
        "adj_d": ("adj_d", "qual_d", "adjd", "adjde", "adj_de", "adjusted_defensive_efficiency"),
        "tempo": ("adj_tempo", "adj_t", "adjt", "tempo", "adjusted_tempo"),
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
        raise ValueError("Torvik CSV must include team, adjusted offense (adjoe), and adjusted defense (adjde).")
    data["team"] = data["team"].astype("string").str.strip().map(canonical_school_name)
    capture_col = "captured_at" if "captured_at" in data.columns else (
        "capture_date" if "capture_date" in data.columns else None
    )
    if capture_col:
        data["_capture_sort"] = pd.to_datetime(data[capture_col], errors="coerce", utc=True)
        data = data.sort_values("_capture_sort").drop_duplicates("team", keep="last")
        data["as_of_date"] = data["_capture_sort"]
        data = data.drop(columns=["_capture_sort"])
    for col in ("adj_o", "adj_d", "tempo", "barthag", "rank", "wab"):
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data.dropna(subset=["team", "adj_o", "adj_d"]).reset_index(drop=True)


def load_current_torvik_ratings(year, data_dir=RAW_DIR):
    """Load automatically cached current-season Torvik ratings."""
    path = Path(data_dir) / f"torvik_current_{int(year)}.csv"
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return normalize_current_torvik_frame(pd.read_csv(path))
