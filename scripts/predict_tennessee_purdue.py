"""Generate a pregame forecast for Tennessee Volunteers at Purdue.

Uses exact school-name aliases rather than ambiguous substring matching.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data import load_team_games, load_schedules, prepare_games
from src.model import ratings_as_of, predict_matchup, estimate_home_court_points

AS_OF = pd.Timestamp("2026-12-11")
AWAY_ALIASES = ("Tennessee Volunteers", "Tennessee")
HOME_ALIASES = ("Purdue Boilermakers", "Purdue")


def key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def resolve_team(ratings, aliases):
    names = ratings.team.astype(str).tolist()
    normalized = {key(name): name for name in names}
    for alias in aliases:
        match = normalized.get(key(alias))
        if match is not None:
            return match
    raise ValueError(
        f"Could not find an exact school-name match for aliases {aliases}. "
        f"Related available names: "
        f"{[name for name in names if any(key(a) in key(name) for a in aliases)]}"
    )


def main():
    raw, errors = load_team_games()
    schedules, schedule_errors = load_schedules()
    if raw.empty:
        raise RuntimeError(f"No downloaded team-box data found. Read errors: {errors}")

    games = prepare_games(raw, schedules)
    ratings = ratings_as_of(games, as_of=AS_OF)
    if ratings.empty:
        raise RuntimeError(
            f"No pregame ratings available before {AS_OF.date()}. "
            f"Rows={len(games)}; columns={list(games.columns)}"
        )

    away = resolve_team(ratings, AWAY_ALIASES)
    home = resolve_team(ratings, HOME_ALIASES)
    home_court = estimate_home_court_points(games, AS_OF, home_team=home)
    forecast = predict_matchup(ratings, away, home, neutral=False, home_court_points=home_court)

    last_games = {}
    for team in (away, home):
        team_rows = games[(games.team == team) & (games.date < AS_OF)]
        if team_rows.empty:
            raise RuntimeError(f"No pregame history found for {team}.")
        last_games[team] = str(team_rows.date.max().date())

    data_dates = games.loc[games.date < AS_OF, "date"]
    result = {
        "game": f"{away} at {home}",
        "as_of": str(AS_OF.date()),
        "venue": "Purdue home court; empirically estimated home-court adjustment applied",
        "estimated_home_court_points": home_court,
        "data_through": str(data_dates.max().date()),
        "away_team": away,
        "home_team": home,
        "last_games": last_games,
        "forecast": forecast,
        "warnings": [
            "Win probability is provisional and not calibrated.",
            "No player availability/injury adjustment is included.",
            "This is a historical pregame projection, not a validated betting edge."
        ],
        "data_warnings": errors + schedule_errors,
    }
    output = Path("data/processed/tennessee_purdue_forecast.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
