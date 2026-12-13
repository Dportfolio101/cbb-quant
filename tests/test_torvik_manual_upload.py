import io

import pandas as pd
import pytest

from src.torvik import (
    download_current_torvik_ratings,
    download_torvik_archives,
    load_current_torvik_ratings,
    load_torvik_archive,
    normalize_current_torvik_frame,
)


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        return None


class FakeSession:
    def __init__(self, frame):
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        self.payload = buffer.getvalue()
        self.urls = []

    def get(self, url, **kwargs):
        self.urls.append(url)
        return FakeResponse(self.payload)


def test_current_torvik_parquet_normalizes_original_column_names(tmp_path):
    raw = pd.DataFrame([
        {"team": f"Team {i}", "adj_oe": 121.2, "adj_de": 94.1,
         "adj_tempo": 68.7, "barthag": 0.97, "as_of_date": "2026-12-12"}
        for i in range(365)
    ])
    session = FakeSession(raw)
    result = download_current_torvik_ratings(2027, data_dir=tmp_path, session=session)
    assert len(result) == 365
    assert result.loc[0, "adj_o"] == 121.2
    assert result.loc[0, "adj_d"] == 94.1
    assert result.loc[0, "tempo"] == 68.7
    assert (tmp_path / "torvik_current_2027.csv").exists()
    loaded = load_current_torvik_ratings(2027, data_dir=tmp_path)
    assert len(loaded) == 365
    assert "torvik_team_results/season=2027" in session.urls[0]


def test_current_torvik_rejects_incomplete_feed(tmp_path):
    raw = pd.DataFrame([{"team": "Connecticut", "adj_oe": 121.2, "adj_de": 94.1}])
    with pytest.raises(ValueError, match="fewer than 300"):
        download_current_torvik_ratings(2027, data_dir=tmp_path, session=FakeSession(raw))


def test_current_torvik_normalizer_accepts_original_headers():
    raw = pd.DataFrame([
        {"team": "Connecticut", "adjoe": 121.2, "adjde": 94.1,
         "adjt": 68.7, "barthag": 0.97, "rank": 1},
        {"team": "Duke", "adjoe": 119.4, "adjde": 95.3,
         "adjt": 69.1, "barthag": 0.95, "rank": 2},
    ])
    result = normalize_current_torvik_frame(raw)
    assert list(result.team) == ["Connecticut", "Duke"]
    assert result.loc[0, "adj_o"] == 121.2
    assert result.loc[0, "adj_d"] == 94.1
    assert result.loc[0, "tempo"] == 68.7


def test_current_torvik_normalizer_rejects_incomplete_file():
    raw = pd.DataFrame([{"team": "Connecticut", "adjoe": 121.2}])
    with pytest.raises(ValueError, match="adjusted offense"):
        normalize_current_torvik_frame(raw)


def test_torvik_daily_parquet_archive_download_and_load(tmp_path):
    rows = []
    for day in ["2026-12-10", "2026-12-11"]:
        for i in range(365):
            rows.append({
                "season": 2027, "date": day, "team": f"Team {i}",
                "adj_oe": 110.0, "adj_de": 100.0, "barthag": 0.75,
                "adj_tempo": 68.0,
            })
    session = FakeSession(pd.DataFrame(rows))
    downloaded, missing = download_torvik_archives(
        start_year=2027, end_year=2027, data_dir=tmp_path, session=session
    )
    assert downloaded == ["torvik_daily_2027.parquet"]
    assert missing == []
    archive = load_torvik_archive(tmp_path)
    assert len(archive) == 730
    assert archive.date.nunique() == 2
    assert archive.team.nunique() == 365
