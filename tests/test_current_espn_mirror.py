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
                {"season": 2027, "team_id": "1", "display_name": "Alpha University"},
                {"season": 2027, "team_id": "2", "display_name": "Beta College"},
            ]),
            "team_box": pd.DataFrame([
                {"season": 2027, "game_id": "g1", "team_id": "1", "opp_team_id": "2",
                 "game_date": "2026-12-10", "home": True, "pts": 80, "opp_pts": 70,
                 "fga": 60, "fta": 20, "oreb": 10, "tov": 11},
                {"season": 2027, "game_id": "g1", "team_id": "2", "opp_team_id": "1",
                 "game_date": "2026-12-10", "home": False, "pts": 70, "opp_pts": 80,
                 "fga": 58, "fta": 18, "oreb": 8, "tov": 13},
            ]),
            "games": pd.DataFrame([
                {"season": 2027, "game_id": "g1", "game_date": "2026-12-10",
                 "home_team_id": "1", "away_team_id": "2", "home_pts": 80,
                 "away_pts": 70, "neutral_site": False}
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
    assert set(boxes.team.dropna()) == {"Alpha University", "Beta College"}
    assert set(boxes.opponent.dropna()) == {"Alpha University", "Beta College"}
    assert set(boxes.home_away) == {"true", "false"}

    schedules, errors = load_schedules(tmp_path)
    assert errors == []
    assert schedules.loc[0, "neutral_site"] == False

    future, errors = load_schedule_games(tmp_path)
    assert errors == []
    assert future.loc[0, "home_display_name"] == "Alpha University"
    assert future.loc[0, "away_display_name"] == "Beta College"
