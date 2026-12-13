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
ARCHIVE_TREE_URL = "https://api.github.com/repos/andreweatherman/toRvik-data/git/trees/main?recursive=1"
ARCHIVE_RAW_BASE = "https://raw.githubusercontent.com/andreweatherman/toRvik-data/main/ratings/archive/by_date/"
USER_AGENT = "Mozilla/5.0 (compatible; CBBQuant/1.0)"


def download_torvik_archives(start_year=2015, end_year=2023, data_dir=RAW_DIR,
                              session=None, weekly=True):
    """Download dated historical snapshots from the public GitHub archive.

    Archive coverage currently ends in April 2023. Years are season-ending
    years; this function never requests the blocked Bart Torvik website.
    """
    start_year = int(start_year)
    end_year = min(int(end_year or 2023), 2023)
    if start_year < 2015 or end_year < start_year:
        raise ValueError("Invalid Torvik archive season range (2015-2023).")
    dest = Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    client = session or requests.Session()
    response = client.get(ARCHIVE_TREE_URL,
                          headers={"User-Agent": USER_AGENT}, timeout=60)
    response.raise_for_status()
    candidates = []
    for item in response.json().get("tree", []):
        path = item.get("path", "")
        match = re.fullmatch(r"ratings/archive/by_date/ratings_archive_(\d{8})\.csv", path)
        if not match:
            continue
        stamp = pd.to_datetime(match.group(1), format="%Y%m%d", errors="coerce")
        if pd.isna(stamp) or stamp.year < start_year - 1 or stamp.year > end_year:
            continue
        candidates.append((stamp, path))
    candidates.sort()
    if weekly:
        by_week = {}
        for stamp, path in candidates:
            iso = stamp.isocalendar()
            by_week[(iso.year, iso.week)] = (stamp, path)
        candidates = sorted(by_week.values())
    downloaded = []
    for stamp, upstream_path in candidates:
        filename = upstream_path.rsplit("/", 1)[-1]
        local_path = dest / f"torvik_archive_{stamp:%Y%m%d}.csv"
        if local_path.exists() and local_path.stat().st_size > 0:
            continue
        file_response = client.get(
            ARCHIVE_RAW_BASE + filename,
            headers={"User-Agent": USER_AGENT}, timeout=60)
        file_response.raise_for_status()
        if file_response.content:
            local_path.write_bytes(file_response.content)
            downloaded.append(local_path.name)
    available_years = {stamp.year for stamp, _ in candidates}
    missing = [year for year in range(start_year, end_year + 1)
               if year not in available_years]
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
    """No automated current-season download is available from permitted sources.

    Upload the official season CSV through the dashboard instead. This method
    intentionally fails fast and never retries endpoints returning HTTP 403.
    """
    raise RuntimeError(
        "Automated current Torvik downloads are blocked from the hosted app. "
        "Upload the current-season team-results CSV in the dashboard instead."
    )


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
    data["team"] = data["team"].astype("string").str.strip()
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
    """Load manually uploaded current-season ratings; never use for backtests."""
    path = Path(data_dir) / f"torvik_current_{int(year)}.csv"
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return normalize_current_torvik_frame(pd.read_csv(path))
