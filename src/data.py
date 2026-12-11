"""SportsDataverse ingestion and normalization for ESPN men's CBB team box scores."""
from pathlib import Path
import re
import requests
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
RELEASE_API = "https://api.github.com/repos/sportsdataverse/sportsdataverse-data/releases/tags/espn_mens_college_basketball_team_boxscores"
ALIASES = {
    "game_id": ["game_id", "event_id", "id"],
    "season": ["season", "season_year"],
    "date": ["game_date", "date", "event_date", "start_date"],
    "team_id": ["team_id", "espn_team_id"],
    "team": ["team_display_name", "team_name", "team_location", "team", "school"],
    "opponent_id": ["opponent_team_id", "opp_team_id", "opponent_id"],
    "opponent": ["opponent_team_display_name", "opponent_team_name", "opponent_display_name", "opponent_name", "opponent", "opp_team"],
    "home_away": ["team_home_away", "home_away", "home_away_flag", "location"],
    "points": ["team_score", "pts", "points", "score", "team_points"],
    "opp_points": ["opponent_team_score", "opp_pts", "opponent_score", "opp_score", "opp_points"],
    "fga": ["field_goals_attempted", "fga", "field_goal_attempts"],
    "fta": ["free_throws_attempted", "fta", "free_throw_attempts"],
    "orb": ["offensive_rebounds", "oreb", "orb", "offensive_rebound"],
    "tov": ["turnovers", "total_turnovers", "tov"],
    "fgm": ["field_goals_made", "fgm"],
    "fg3m": ["three_point_field_goals_made", "fg3m", "three_pointers_made"],
    "fg3a": ["three_point_field_goals_attempted", "fg3a", "three_pointers_attempted"],
    "ftm": ["free_throws_made", "ftm"],
    "dreb": ["defensive_rebounds", "dreb"],
    "team_winner": ["team_winner", "win"],
}
def norm(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")

def normalize_columns(frame):
    out = frame.copy()
    lookup = {norm(col): col for col in out.columns}
    rename = {}
    for target, candidates in ALIASES.items():
        for candidate in candidates:
            if norm(candidate) in lookup:
                rename[lookup[norm(candidate)]] = target
                break
    out = out.rename(columns=rename)
    if "date" in out:
        out["date"] = pd.to_datetime(out["date"], errors="coerce", utc=True).dt.tz_convert(None)
    for col in ["points", "opp_points", "fga", "fta", "orb", "tov", "fgm", "fg3m", "fg3a", "ftm", "dreb", "season"]:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "home_away" in out:
        out["home_away"] = out["home_away"].astype(str).str.lower().str.strip()
    for col in ["team", "opponent"]:
        if col in out:
            out[col] = out[col].astype("string").str.strip()
    return out

def download_seasons(start_year=2005, end_year=None, data_dir=RAW_DIR):
    """Download missing season files; existing files are never overwritten."""
    end_year = end_year or pd.Timestamp.utcnow().year + 1
    dest = Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    response = session.get(RELEASE_API, timeout=30)
    response.raise_for_status()
    release = response.json()
    assets_response = session.get(release["assets_url"] + "?per_page=100&page=1", timeout=30)
    assets_response.raise_for_status()
    assets = assets_response.json()
    by_year = {}
    for asset in assets:
        match = re.fullmatch(r"team_box_([0-9]{4})[.]parquet", asset.get("name", ""))
        if match:
            by_year[int(match.group(1))] = asset["browser_download_url"]
    downloaded, missing, skipped = [], [], []
    for year in range(int(start_year), int(end_year) + 1):
        name = f"team_box_{year}.parquet"
        path = dest / name
        if path.exists() and path.stat().st_size > 0:
            skipped.append(name)
            continue
        url = by_year.get(year)
        if not url:
            missing.append(year)
            continue
        result = session.get(url, timeout=180)
        result.raise_for_status()
        path.write_bytes(result.content)
        downloaded.append(name)
    return downloaded, missing

def load_team_games(data_dir=RAW_DIR):
    frames, errors = [], []
    for file in sorted(Path(data_dir).glob("*.parquet")):
        try:
            data = normalize_columns(pd.read_parquet(file))
            data["source_file"] = file.name
            frames.append(data)
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")
    if not frames:
        return pd.DataFrame(), errors
    data = pd.concat(frames, ignore_index=True, sort=False)
    keys = [key for key in ["game_id", "team_id"] if key in data.columns]
    if len(keys) == 2:
        data = data.drop_duplicates(keys, keep="last")
    elif {"game_id", "team"}.issubset(data.columns):
        data = data.drop_duplicates(["game_id", "team"], keep="last")
    return data, errors

def prepare_games(frame):
    if frame.empty:
        return frame.copy()
    data = frame.copy()
    required = {"fga", "fta", "orb", "tov"}
    if required.issubset(data.columns):
        # Standard box-score possession estimate. Do not silently fabricate missing inputs.
        data["poss_est"] = data["fga"] - data["orb"].fillna(0) + data["tov"].fillna(0) + 0.475 * data["fta"].fillna(0)
    else:
        data["poss_est"] = np.nan
    if "home_away" in data:
        side = data["home_away"].astype(str).str.lower()
        data["is_home"] = side.isin(["home", "h", "1", "true"])
        data["is_away"] = side.isin(["away", "a", "0", "false"])
        data["is_neutral"] = side.isin(["neutral", "n"])
    else:
        data["is_home"] = False
        data["is_away"] = False
        data["is_neutral"] = False
    return data
