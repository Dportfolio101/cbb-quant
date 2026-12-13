"""Free, date-stamped Bart Torvik T-Rank archive ingestion.

The upstream archive contains daily snapshots (2014-15 onward). We only ever
select snapshots strictly earlier than the requested prediction date.
"""
from pathlib import Path
import io
import re
import pandas as pd
import requests

RAW_DIR = Path("data/raw")
BASE_URL = "https://raw.githubusercontent.com/andreweatherman/toRvik-data/main/ratings/archive/by_year/full_{year}.csv"
# Public parquet mirror of Torvik's published ratings. It avoids the
# JavaScript challenge/403 responses from barttorvik.com in hosted apps.
MIRROR_BASE = "https://basketball-data.billmill.org/ncaam/torvik"
CURRENT_PARQUET = MIRROR_BASE + "/team_results/season={year}/data.parquet"
DAILY_PARQUET = MIRROR_BASE + "/ratings_daily/season={year}/data.parquet"
USER_AGENT = "Mozilla/5.0 (compatible; CBBQuant/1.0)"


def _read_mirror_parquet(url, session=None):
    """Read a parquet file from the public college-basketball data mirror."""
    client = session or requests.Session()
    response = client.get(url, headers={"User-Agent": USER_AGENT}, timeout=120)
    response.raise_for_status()
    if not response.content:
        raise ValueError(f"Empty parquet response from {url}")
    return pd.read_parquet(io.BytesIO(response.content))


def _mirror_ratings_to_archive(frame):
    """Normalize mirror daily ratings to the local archive schema."""
    data = frame.copy()
    data.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
                    for c in data.columns]
    aliases = {
        "team": ("team", "team_name"),
        "date": ("date", "as_of_date"),
        "adj_o": ("adj_o", "adj_oe", "adjo"),
        "adj_d": ("adj_d", "adj_de", "adjd"),
        "tempo": ("tempo", "adj_tempo", "adj_t", "adjt"),
        "barthag": ("barthag",),
        "rank": ("rank", "rk", "barthag_rk"),
        "wab": ("wab",),
    }
    rename = {}
    for target, options in aliases.items():
        source = next((name for name in options if name in data.columns), None)
        if source:
            rename[source] = target
    data = data.rename(columns=rename)
    required = {"team", "date", "adj_o", "adj_d"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError("Public Torvik mirror missing required columns: " +
                         ", ".join(sorted(missing)))
    if "tempo" not in data.columns:
        data["tempo"] = pd.NA
    data["date"] = pd.to_datetime(data["date"], errors="coerce", utc=True).dt.tz_convert(None)
    data["team"] = data["team"].astype("string").str.strip()
    for col in ("adj_o", "adj_d", "tempo", "barthag", "rank", "wab"):
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data.dropna(subset=["team", "date", "adj_o", "adj_d"])


def download_torvik_archives(start_year=2015, end_year=None, data_dir=RAW_DIR,
                              session=None, weekly=False):
    """Download dated Torvik snapshots from the public mirror, one parquet per season.

    Mirror season years are ending years. Snapshots are stored individually so
    the existing strict pregame as-of selector can prevent future leakage.
    """
    start_year = int(start_year)
    end_year = int(end_year or (pd.Timestamp.utcnow().year + 1))
    if start_year < 2010 or end_year < start_year:
        raise ValueError("Invalid Torvik archive season range.")
    dest = Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    downloaded, missing = [], []
    for year in range(start_year, end_year + 1):
        url = DAILY_PARQUET.format(year=year)
        try:
            daily = _mirror_ratings_to_archive(_read_mirror_parquet(url, session=session))
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                missing.append(year)
                continue
            raise
        if daily.empty:
            missing.append(year)
            continue
        snapshots = sorted(daily["date"].dropna().dt.normalize().unique())
        if weekly:
            selected = {}
            for stamp in snapshots:
                iso = pd.Timestamp(stamp).isocalendar()
                selected[(iso.year, iso.week)] = stamp
            snapshots = sorted(selected.values())
        for stamp in snapshots:
            snapshot_date = pd.Timestamp(stamp).normalize()
            path = dest / f"torvik_archive_{snapshot_date:%Y%m%d}.csv"
            frame = daily.loc[daily.date.dt.normalize() == snapshot_date].copy()
            if frame.empty:
                continue
            frame.to_csv(path, index=False)
            downloaded.append(path.name)
    return downloaded, missing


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
    data["team"] = data["team"].astype("string").str.strip()
    data["date"] = pd.to_datetime(data["date"], errors="coerce", utc=True).dt.tz_convert(None)
    for col in ("adj_o", "adj_d", "tempo", "barthag", "rank", "wab"):
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data.dropna(subset=["team", "date", "adj_o", "adj_d"])


def load_torvik_archive(data_dir=RAW_DIR):
    """Load locally cached date-stamped snapshots; ignore legacy season-wide files."""
    frames = []
    for path in sorted(Path(data_dir).glob("torvik_archive_*.csv")):
        match = re.fullmatch(r"torvik_archive_(\d{8})", path.stem)
        if not match:
            continue
        snapshot_date = pd.to_datetime(match.group(1), format="%Y%m%d")
        try:
            frames.append(_normalize_archive(pd.read_csv(path), snapshot_date))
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
    """Download current-season T-Rank ratings from the public parquet mirror."""
    dest = Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"torvik_current_{int(year)}.csv"
    frame = _read_mirror_parquet(CURRENT_PARQUET.format(year=int(year)), session=session)
    frame.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")
                     for c in frame.columns]
    frame = frame.rename(columns={
        "adj_oe": "adj_o", "adj_de": "adj_d", "adj_tempo": "tempo",
        "barthag_rk": "rank",
    })
    if not {"team", "adj_o", "adj_d"}.issubset(frame.columns):
        raise ValueError("Public Torvik mirror is missing team, adjusted offense, or adjusted defense.")
    frame.to_csv(path, index=False)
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
