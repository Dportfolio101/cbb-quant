import numpy as np
import pandas as pd
import pytest

from src.data import prepare_conference_standings
from src.resume import estimate_wab, project_end_season_wab, conference_power_ratings


def test_prepare_conference_standings_pivots_and_ranks():
    raw = pd.DataFrame([
        {"season": 2027, "group_id": "1", "group_name": "SEC", "group_short_name": "SEC",
         "team_id": 1, "team_display_name": "Alpha", "stat_name": "wins", "value": 9},
        {"season": 2027, "group_id": "1", "group_name": "SEC", "group_short_name": "SEC",
         "team_id": 1, "team_display_name": "Alpha", "stat_name": "losses", "value": 1},
        {"season": 2027, "group_id": "1", "group_name": "SEC", "group_short_name": "SEC",
         "team_id": 2, "team_display_name": "Beta", "stat_name": "wins", "value": 7},
        {"season": 2027, "group_id": "1", "group_name": "SEC", "group_short_name": "SEC",
         "team_id": 2, "team_display_name": "Beta", "stat_name": "losses", "value": 3},
    ])
    table = prepare_conference_standings(raw)
    assert len(table) == 2
    assert table.loc[table.team_display_name == "Alpha", "conference_rank"].iloc[0] == 1


def test_conference_power_rankings_are_separate_from_resume_standings():
    ratings = pd.DataFrame([
        {"team": "Alpha", "off_adj": 115.0, "def_adj": 95.0},
        {"team": "Beta", "off_adj": 110.0, "def_adj": 100.0},
        {"team": "Gamma", "off_adj": 108.0, "def_adj": 103.0},
    ])
    standings = pd.DataFrame([
        {"team_display_name": "Alpha", "group_name": "SEC"},
        {"team_display_name": "Beta", "group_name": "SEC"},
        {"team_display_name": "Gamma", "group_name": "ACC"},
    ])
    conferences, teams = conference_power_ratings(ratings, standings)
    assert conferences.iloc[0].conference == "SEC"
    assert teams.loc[teams.team == "Alpha", "conference_team_rank"].iloc[0] == 1


def test_wab_estimate_uses_actual_wins_minus_bubble_expected_wins():
    ratings = pd.DataFrame([
        {"team": f"T{i}", "off_adj": 120.0 - i, "def_adj": 90.0}
        for i in range(50)
    ])
    rows = []
    for i in range(50):
        opponent = f"T{(i + 1) % 50}"
        rows.append({"date": pd.Timestamp("2026-12-01"), "team": f"T{i}",
                     "opponent": opponent, "points": 80, "opp_points": 70,
                     "is_home": True, "is_away": False, "neutral_site": False})
    games = pd.DataFrame(rows)
    wab = estimate_wab(games, ratings, "2026-12-02")
    assert len(wab) == 50
    assert (wab.actual_wins == 1).all()
    assert np.allclose(wab.wab_estimate, wab.actual_wins - wab.bubble_expected_wins)
    assert wab.wab_method.str.contains("not NCAA NET-based").all()



def test_project_end_season_wab_adds_future_schedule_expectations():
    ratings = pd.DataFrame([
        {"team": f"T{i}", "off_adj": 120.0 - i, "def_adj": 90.0}
        for i in range(50)
    ])
    rows = []
    for i in range(50):
        rows.append({"date": pd.Timestamp("2026-12-01"), "team": f"T{i}",
                     "opponent": f"T{(i + 1) % 50}", "points": 80, "opp_points": 70,
                     "is_home": True, "is_away": False, "neutral_site": False})
    games = pd.DataFrame(rows)
    schedule = pd.DataFrame([{
        "date": pd.Timestamp("2026-12-03"), "home_display_name": "T0",
        "away_display_name": "T1", "neutral_site": False,
        "status_type_completed": False, "status_type_state": "pre"
    }])
    projected = project_end_season_wab(games, schedule, ratings, "2026-12-02")
    assert not projected.empty
    assert projected.loc[projected.team == "T0", "remaining_games"].iloc[0] == 1
    assert projected.projected_final_wab.notna().all()
