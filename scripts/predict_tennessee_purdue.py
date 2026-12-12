"""Generate a pregame matchup forecast from downloaded real data.

Run from any working directory; the repo root is added to sys.path below.
"""
import json
import re
from pathlib import Path
import sys

# Match the standalone backtest runner: make the repository root importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data import load_team_games, load_schedules, prepare_games
from src.model import ratings_as_of, predict_matchup

AS_OF = pd.Timestamp("2026-12-11")
AWAY_QUERY = "Tennessee"
HOME_QUERY = "Purdue"


def key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def resolve_team(ratings, query):
    names = ratings.team.astype(str).tolist()
    q = key(query)
    exact = [name for name in names if key(name) == q]
    matches = exact or [name for name in names if q in key(name)]
    if len(matches) != 1:
        raise ValueError(f"Could not uniquely resolve {query!r}; matches={matches}")
    return matches[0]


raw, errors = load_team_games()
schedules, schedule_errors = load_schedules()
if raw.empty:
    raise SystemExit("No downloaded team-box data found.")
games = prepare_games(raw, schedules)
ratings = ratings_as_of(games, as_of=AS_OF)
if ratings.empty:
    raise SystemExit("No pregame ratings available.")
away = resolve_team(ratings, AWAY_QUERY)
home = resolve_team(ratings, HOME_QUERY)
forecast = predict_matchup(ratings, away, home, neutral=False)

# Verify the model only used games strictly before the matchup date.
for team in (away, home):
    team_rows = games[(games.team == team) & (games.date < AS_OF)]
    if team_rows.empty:
        raise SystemExit(f"No pregame history found for {team}.")
    forecast[f"{key(team)}_last_game"] = str(team_rows.date.max().date())

result = {
    "game": f"{away} at {home}",
    "as_of": str(AS_OF.date()),
    "venue": "Purdue home court; home-court adjustment applied",
    "data_through": str(games.loc[games.date < AS_OF, "date"].max().date()),
    "away_team": away,
    "home_team": home,
    "forecast": forecast,
    "warnings": [
        "Win probability is provisional and not calibrated.",
        "No player availability/injury adjustment is included.",
        "This is a model projection, not a validated betting edge."
    ],
    "data_warnings": errors + schedule_errors,
}
Path("data/processed").mkdir(parents=True, exist_ok=True)
Path("data/processed/tennessee_purdue_forecast.json").write_text(
    json.dumps(result, indent=2, default=str)
)
print(json.dumps(result, indent=2, default=str))
