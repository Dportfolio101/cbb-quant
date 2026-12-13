import io

import pandas as pd

from src.data import download_current_espn_season, load_team_games, load_schedules, load_schedule_games


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        return None


class FakeSession:
    def __init__(self):
        self.frames = {
            "team_seasons": pd.DataFrame([
                {"season": 2027, "team_id": str(i), "display_name": f"Team {i}"}
                for i in range(300)
            ]),
            "team_box": pd.DataFrame([
                {
                    "season": 2027, "game_id": f"g{game}", "team_id": team_id,
                    "opp_team_id": opp_id, "game_date": "2026-12-10",
                    "home": is_home, "pts": pts, "opp_pts": opp_pts,
                    "fga": 60, "fta": 20, "oreb": 10, "tov": 11
                }
                for game in range(250)
                for team_id, opp_id, is_home, pts, opp_pts in [
                    ("1", "2", True, 80, 70), ("2", "1", False, 70, 80)
                ]
            ]),
            "games": pd.DataFrame([
                {
                    "season": 2027, "game_id": f"g{game}", "game_date": "2026-12-10",
                    "home_team_id": "1", "away_team_id": "2", "home_pts": 80,
                    "away_pts": 70, "neutral_site": False
                }
                for game in range(250)
            ]),
        }

    def get(self, url, **kwargs):
        dataset = url.split("/espn/")[1].split("/season=")[0]
        buffer = io.BytesIO()
        self.frames[dataset].to_parquet(buffer, index=False)
        return FakeResponse(buffer.getvalue())


def test_current_espn_mirror_download_creates_model_ready_files(tmp_path):
    files = download_current_espn_season(2027, data_dir=tmp_path, session=FakeSession())
    assert files == ["team_box_2027.parquet", "mbb_schedule_2027.parquet"]

    boxes, errors = load_team_games(tmp_path)
    assert errors == []
    assert set(boxes.team.dropna()) == {"Team 1", "Team 2"}
    assert set(boxes.opponent.dropna()) == {"Team 1", "Team 2"}
    assert set(boxes.home_away) == {"true", "false"}

    schedules, errors = load_schedules(tmp_path)
    assert errors == []
    assert schedules.loc[0, "neutral_site"] == False

    future, errors = load_schedule_games(tmp_path)
    assert errors == []
    assert future.loc[0, "home_display_name"] == "Team 1"
    assert future.loc[0, "away_display_name"] == "Team 2"
