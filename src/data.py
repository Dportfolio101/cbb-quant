"""Public ESPN/hoopR data ingestion with schema-aware validation."""
from pathlib import Path
import io
import re
import requests
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
RELEASES = {
    "team": ("https://api.github.com/repos/sportsdataverse/sportsdataverse-data/releases/tags/espn_mens_college_basketball_team_boxscores", r"team_box_([0-9]{4})[.]parquet"),
    "schedule": ("https://api.github.com/repos/sportsdataverse/sportsdataverse-data/releases/tags/espn_mens_college_basketball_schedules", r"mbb_schedule_([0-9]{4})[.]parquet"),
    "standings": ("https://api.github.com/repos/sportsdataverse/sportsdataverse-data/releases/tags/espn_mens_college_basketball_standings", r"standings_([0-9]{4})[.]parquet"),
}
ALIASES = {
    "game_id": ["game_id", "event_id", "id"], "season": ["season", "season_year"],
    "date": ["game_date", "date", "event_date", "start_date"],
    "team_id": ["team_id", "espn_team_id"], "team": ["team_location", "team_short_display_name", "team_display_name", "team_name", "team", "school"],
    "opponent_id": ["opponent_team_id", "opp_team_id", "opponent_id"],
    "opponent": ["opponent_team_location", "opponent_team_short_display_name", "opponent_team_display_name", "opponent_team_name", "opponent_display_name", "opponent_name", "opponent", "opp_team"],
    "home_away": ["team_home_away", "home_away", "home_away_flag", "location", "home"],
    "points": ["team_score", "pts", "points", "score", "team_points"],
    "opp_points": ["opponent_team_score", "opp_pts", "opponent_score", "opp_score", "opp_points"],
    "fga": ["field_goals_attempted", "fga", "field_goal_attempts"],
    "fta": ["free_throws_attempted", "fta", "free_throw_attempts"],
    "orb": ["offensive_rebounds", "oreb", "orb", "offensive_rebound"],
    "tov": ["turnovers", "total_turnovers", "tov"],
    "fgm": ["field_goals_made", "fgm"], "fg3m": ["three_point_field_goals_made", "fg3m"],
    "fg3a": ["three_point_field_goals_attempted", "fg3a"], "ftm": ["free_throws_made", "ftm"],
    "dreb": ["defensive_rebounds", "dreb"], "neutral_site": ["neutral_site", "neutral"],
}
def norm(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")

# ESPN feeds occasionally mix school names and school-plus-mascot labels.
# Strip only a known trailing mascot token; never fuzzy-match school identities.
_MASCOT_SUFFIXES = {
    "wildcats", "wildcat", "knights", "knight", "bulldogs", "bulldog",
    "tigers", "eagles", "bears", "lions", "panthers", "hawks", "falcons",
    "cougars", "rams", "warriors", "spartans", "wolverines", "buckeyes",
    "badgers", "gophers", "boilermakers", "hoosiers", "fighting illini",
    "nittany lions", "terrapins", "retrievers", "blue hens", "blue devils",
    "tar heels", "demon deacons", "wolfpack", "hokies", "cavaliers",
    "seminoles", "hurricanes", "orange", "cardinals", "golden eagles",
    "red storm", "musketeers", "friars", "hoyas", "jays", "bluejays",
    "ramblers", "flames", "rainbow warriors", "aztecs", "utes", "aggies",
    "longhorns", "sooners", "cowboys", "jayhawks", "cyclones",
    "mountaineers", "razorbacks", "rebels", "runnin rebels", "broncos",
    "pirates", "miners", "mustangs", "comets", "roadrunners", "gauchos",
    "matadors", "titans", "bison", "jaguars", "billikens", "billikens",
    "explorers", "colonials", "patriots", "phoenix", "penguins",
    "redhawks", "seawolves", "bearcats", "bobcats", "thunderbirds",
    "lumberjacks", "skyhawks", "trailblazers", "toppers", "racers",
    "governors", "blue raiders", "golden flashes", "zips", "falcons",
    "fighting hawks", "fighting camels", "chanticleers", "dolphins",
    "shockers", "salukis", "sycamores", "purple aces", "flames",
    "fighting irish", "scarlet knights", "red raiders", "redbirds",
    "black bears", "great danes", "retrievers", "terriers", "jaspers",
    "peacocks", "stags", "seahawks", "phoenix", "battling bishops",
    "mavericks", "lopes", "antelope", "pilots", "toreros", "gaels",
    "dons", "broncs", "matadors", "rattlers", "hornets", "thundering herd",
    "hilltoppers", "salukis", "mean green", "owls", "pirates", "bucs"
}
_MASCOT_SUFFIXES = sorted(_MASCOT_SUFFIXES, key=len, reverse=True)

def canonical_school_name(value):
    """Remove a known trailing mascot label while preserving the school name."""
    if pd.isna(value):
        return value
    name = re.sub(r"\s+", " ", str(value)).strip()
    lowered = name.casefold()
    for mascot in _MASCOT_SUFFIXES:
        suffix = " " + mascot
        if lowered.endswith(suffix) and len(name) > len(suffix):
            return name[:-len(suffix)].strip()
    return name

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
            out[col] = out[col].astype("string").str.strip().map(canonical_school_name)
    return out

def download_seasons(start_year=2005, end_year=None, data_dir=RAW_DIR):
    """Download missing team-box and schedule Parquet files; never overwrite local files."""
    end_year = int(end_year or pd.Timestamp.now(tz='UTC').year + 1)
    dest = Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    downloaded, missing = [], []
    for kind, (release_api, pattern) in RELEASES.items():
        response = session.get(release_api, timeout=30)
        response.raise_for_status()
        release = response.json()
        assets_response = session.get(release["assets_url"] + "?per_page=100&page=1", timeout=30)
        assets_response.raise_for_status()
        assets = assets_response.json()
        by_year = {}
        for asset in assets:
            match = re.fullmatch(pattern, asset.get("name", ""))
            if match:
                by_year[int(match.group(1))] = asset["browser_download_url"]
        for year in range(int(start_year), end_year + 1):
            name = f"team_box_{year}.parquet" if kind == "team" else (f"mbb_schedule_{year}.parquet" if kind == "schedule" else f"standings_{year}.parquet")
            path = dest / name
            if path.exists() and path.stat().st_size > 0:
                continue
            url = by_year.get(year)
            if not url:
                if kind != "standings":
                    missing.append(f"{kind}:{year}")
                continue
            result = session.get(url, timeout=180)
            result.raise_for_status()
            path.write_bytes(result.content)
            downloaded.append(name)
    return downloaded, missing


def download_current_espn_season(year, data_dir=RAW_DIR, session=None):
    """Refresh the live ESPN team boxes and schedule from the public data mirror.

    The mirror's current-season partitions are updated daily. Historical
    seasons continue to come from the SportsDataverse release files above.
    """
    year = int(year)
    client = session or requests.Session()
    base = "https://basketball-data.billmill.org/ncaam/espn"
    dest = Path(data_dir)
    dest.mkdir(parents=True, exist_ok=True)

    def fetch(dataset):
        url = f"{base}/{dataset}/season={year}/data.parquet"
        response = client.get(url, timeout=90)
        response.raise_for_status()
        if not response.content:
            raise ValueError(f"Empty ESPN data response: {dataset} {year}")
        return pd.read_parquet(io.BytesIO(response.content))

    teams = fetch("team_seasons")
    required_team_cols = {"team_id", "display_name"}
    if not required_team_cols.issubset(teams.columns):
        raise ValueError("Current ESPN team lookup is missing team_id/display_name.")
    # ESPN display_name often includes the mascot (e.g. "Kentucky Wildcats").
    # Prefer short_display_name so every source uses the school name consistently.
    canonical_col = (
        "short_display_name"
        if "short_display_name" in teams.columns
        else "display_name"
    )
    team_lookup = teams[["team_id", "display_name"]].copy()
    if canonical_col != "display_name":
        team_lookup["display_name"] = teams[canonical_col].combine_first(
            team_lookup["display_name"]
        )
    team_lookup["display_name"] = team_lookup["display_name"].astype("string").str.strip()
    team_lookup = team_lookup.drop_duplicates("team_id")
    if team_lookup["team_id"].nunique() < 300:
        raise ValueError("Current ESPN team lookup contains fewer than 300 teams.")

    boxes = fetch("team_box")
    required_box_cols = {"game_id", "team_id", "opp_team_id", "game_date", "pts", "opp_pts"}
    if not required_box_cols.issubset(boxes.columns):
        raise ValueError("Current ESPN team-box feed is missing required model fields.")
    if len(boxes) < 500:
        raise ValueError(f"Current ESPN team-box feed is unexpectedly small ({len(boxes)} rows).")
    boxes = boxes.merge(
        team_lookup.rename(columns={"team_id": "team_id", "display_name": "team_display_name"}),
        on="team_id", how="left", validate="many_to_one"
    )
    boxes = boxes.merge(
        team_lookup.rename(columns={"team_id": "opp_team_id", "display_name": "opponent_team_display_name"}),
        on="opp_team_id", how="left", validate="many_to_one"
    )
    if boxes["team_display_name"].isna().any() or boxes["opponent_team_display_name"].isna().any():
        raise ValueError("Current ESPN team-box feed has unmatched team IDs.")
    box_path = dest / f"team_box_{year}.parquet"
    box_temp = box_path.with_suffix(".parquet.tmp")
    boxes.to_parquet(box_temp, index=False)
    box_temp.replace(box_path)

    games = fetch("games")
    required_game_cols = {"game_id", "game_date", "home_team_id", "away_team_id", "neutral_site"}
    if not required_game_cols.issubset(games.columns):
        raise ValueError("Current ESPN games feed is missing required schedule fields.")
    if len(games) < 250:
        raise ValueError(f"Current ESPN schedule feed is unexpectedly small ({len(games)} games).")
    home_lookup = team_lookup.rename(columns={"team_id": "home_team_id", "display_name": "home_display_name"})
    away_lookup = team_lookup.rename(columns={"team_id": "away_team_id", "display_name": "away_display_name"})
    schedule = games.merge(home_lookup, on="home_team_id", how="left", validate="many_to_one")
    schedule = schedule.merge(away_lookup, on="away_team_id", how="left", validate="many_to_one")
    schedule["date"] = pd.to_datetime(schedule["game_date"], errors="coerce", utc=True).dt.tz_convert(None)
    schedule["status_type_completed"] = schedule["home_pts"].notna() & schedule["away_pts"].notna()
    schedule["status_type_state"] = schedule["status_type_completed"].map({True: "post", False: "pre"})
    schedule = schedule.dropna(subset=["home_display_name", "away_display_name", "date"])
    schedule_path = dest / f"mbb_schedule_{year}.parquet"
    schedule_temp = schedule_path.with_suffix(".parquet.tmp")
    schedule.to_parquet(schedule_temp, index=False)
    schedule_temp.replace(schedule_path)
    return [box_path.name, schedule_path.name]
def _load_parquets(pattern, normalizer=True):
    frames, errors = [], []
    for file in sorted(RAW_DIR.glob(pattern)):
        try:
            data = normalize_columns(pd.read_parquet(file)) if normalizer else pd.read_parquet(file)
            data["source_file"] = file.name
            frames.append(data)
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")
    return (pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()), errors

def load_team_games(data_dir=RAW_DIR):
    frames, errors = [], []
    for file in sorted(Path(data_dir).glob("team_box_*.parquet")):
        try:
            data = normalize_columns(pd.read_parquet(file))
            data["source_file"] = file.name
            frames.append(data)
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")
    if not frames:
        return pd.DataFrame(), errors
    data = pd.concat(frames, ignore_index=True, sort=False)
    # Re-apply canonicalization after concatenating all seasons. Different ESPN
    # partitions can expose different name fields, so normalizing each file
    # alone is not sufficient to guarantee one label per school in the app.
    for col in ["team", "opponent"]:
        if col in data.columns:
            data[col] = data[col].astype("string").str.strip().map(canonical_school_name)
    keys = [key for key in ["game_id", "team_id"] if key in data.columns]
    if len(keys) == 2:
        data = data.drop_duplicates(keys, keep="last")
    elif {"game_id", "team"}.issubset(data.columns):
        data = data.drop_duplicates(["game_id", "team"], keep="last")
    return data, errors

def load_schedules(data_dir=RAW_DIR):
    frames, errors = [], []
    for file in sorted(Path(data_dir).glob("mbb_schedule_*.parquet")):
        try:
            raw = pd.read_parquet(file)
            cols = {norm(c): c for c in raw.columns}
            gid = cols.get("game_id") or cols.get("id")
            neutral = cols.get("neutral_site")
            if gid and neutral:
                part = raw[[gid, neutral]].rename(columns={gid: "game_id", neutral: "neutral_site"})
                frames.append(part)
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")
    if not frames:
        return pd.DataFrame(columns=["game_id", "neutral_site"]), errors
    data = pd.concat(frames, ignore_index=True).drop_duplicates("game_id", keep="last")
    data["neutral_site"] = _parse_boolean_series(data["neutral_site"])
    return data, errors

def _parse_boolean_series(values):
    """Normalize ESPN boolean-like venue flags without guessing unknown values."""
    def parse(value):
        if pd.isna(value):
            return pd.NA
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, float, np.integer, np.floating)):
            if value == 1:
                return True
            if value == 0:
                return False
            return pd.NA
        token = str(value).strip().lower()
        if token in {"true", "t", "yes", "y", "1", "neutral"}:
            return True
        if token in {"false", "f", "no", "n", "0", "non-neutral", "nonneutral"}:
            return False
        return pd.NA
    return pd.Series(pd.array([parse(v) for v in values], dtype="boolean"), index=values.index)


def prepare_games(frame, schedules=None):
    if frame.empty:
        return frame.copy()
    data = frame.copy()
    required = {"fga", "fta", "orb", "tov"}
    if required.issubset(data.columns):
        data["poss_est"] = data["fga"] - data["orb"] + data["tov"] + 0.475 * data["fta"]
    else:
        data["poss_est"] = np.nan
    if "home_away" in data:
        side = data["home_away"].astype(str).str.lower()
        data["is_home"] = side.isin(["home", "h", "1", "true"])
        data["is_away"] = side.isin(["away", "a", "0", "false"])
    else:
        data["is_home"] = False
        data["is_away"] = False
    if schedules is not None and not schedules.empty and "game_id" in data:
        # Schedule metadata is authoritative; discard any conflicting box-score flag.
        data = data.drop(columns=["neutral_site"], errors="ignore")
        venue = schedules[["game_id", "neutral_site"]].drop_duplicates("game_id", keep="last").copy()
        venue["neutral_site"] = _parse_boolean_series(venue["neutral_site"])
        data = data.merge(venue, on="game_id", how="left", validate="many_to_one")
    elif "neutral_site" in data:
        data["neutral_site"] = _parse_boolean_series(data["neutral_site"])
    else:
        data["neutral_site"] = pd.Series(pd.array([pd.NA] * len(data), dtype="boolean"), index=data.index)
    return data

 
def load_standings(data_dir=RAW_DIR):
    """Load season-specific ESPN conference standings snapshots."""
    frames, errors = [], []
    for file in sorted(Path(data_dir).glob("standings_*.parquet")):
        try:
            frame = pd.read_parquet(file)
            frame["source_file"] = file.name
            frames.append(frame)
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")
    if not frames:
        return pd.DataFrame(), errors
    return pd.concat(frames, ignore_index=True, sort=False), errors


def prepare_conference_standings(raw):
    """Pivot ESPN's long-form standings stats into one row per team."""
    if raw.empty:
        return pd.DataFrame()
    keys = [c for c in ["season", "group_id", "group_name", "group_short_name",
                         "team_id", "team_display_name", "team_name"] if c in raw.columns]
    if not {"stat_name", "value"}.issubset(raw.columns) or not keys:
        return pd.DataFrame()
    data = raw.copy()
    data["stat_name"] = data["stat_name"].astype(str).str.strip()
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    wide = data.pivot_table(index=keys, columns="stat_name", values="value", aggfunc="first").reset_index()
    wide.columns.name = None
    aliases = {"wins": ["wins", "W"], "losses": ["losses", "L"],
               "conference_wins": ["conferenceWins", "confWins", "conference_wins"],
               "conference_losses": ["conferenceLosses", "confLosses", "conference_losses"],
               "win_pct": ["winPercent", "win_pct", "PCT"]}
    for target, options in aliases.items():
        found = next((name for name in options if name in wide.columns), None)
        if found and found != target:
            wide = wide.rename(columns={found: target})
    if "wins" not in wide or "losses" not in wide:
        return pd.DataFrame()
    wide["wins"] = pd.to_numeric(wide["wins"], errors="coerce")
    wide["losses"] = pd.to_numeric(wide["losses"], errors="coerce")
    if "conference_wins" in wide and "conference_losses" in wide:
        wide["conference_wins"] = pd.to_numeric(wide["conference_wins"], errors="coerce")
        wide["conference_losses"] = pd.to_numeric(wide["conference_losses"], errors="coerce")
        wide["conference_win_pct"] = wide.conference_wins / (wide.conference_wins + wide.conference_losses).replace(0, np.nan)
        wide = wide.sort_values(["season", "group_name", "conference_win_pct", "wins"], ascending=[True, True, False, False])
        wide["conference_rank"] = wide.groupby(["season", "group_name"]).cumcount() + 1
    else:
        wide["conference_rank"] = wide.groupby(["season", "group_name"])["wins"].rank(method="min", ascending=False)
    if "team_display_name" in wide:
        wide["team_display_name"] = wide["team_display_name"].map(canonical_school_name)
    return wide


def load_schedule_games(data_dir=RAW_DIR):
    """Load full schedule metadata needed for future-game WAB projections."""
    frames, errors = [], []
    columns = ["game_id", "season", "date", "home_display_name", "away_display_name",
               "neutral_site", "status_type_completed", "status_type_state"]
    for file in sorted(Path(data_dir).glob("mbb_schedule_*.parquet")):
        try:
            raw = pd.read_parquet(file)
            available = [col for col in columns if col in raw.columns]
            if not {"game_id", "date", "home_display_name", "away_display_name"}.issubset(available):
                errors.append(f"{file.name}: missing future-schedule fields")
                continue
            part = raw[available].copy()
            for col in ["home_display_name", "away_display_name"]:
                if col in part.columns:
                    part[col] = part[col].astype("string").str.strip().map(canonical_school_name)
            part["date"] = pd.to_datetime(part["date"], errors="coerce", utc=True).dt.tz_convert(None)
            part["source_file"] = file.name
            frames.append(part)
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")
    if not frames:
        return pd.DataFrame(columns=columns), errors
    schedule = pd.concat(frames, ignore_index=True, sort=False)
    return schedule.drop_duplicates("game_id", keep="last"), errors
