import pandas as pd
import pytest
from src.torvik import _normalize_archive, torvik_ratings_as_of


def test_torvik_snapshot_is_strictly_pregame():
    raw = pd.DataFrame([
        {"rank": 1, "team": "Alpha", "date": "2025-01-01", "barthag": .9,
         "adj_o": 120, "adj_d": 90, "adj_tempo": 70, "wab": 2.0},
        {"rank": 2, "team": "Beta", "date": "2025-01-01", "barthag": .8,
         "adj_o": 115, "adj_d": 95, "adj_tempo": 68, "wab": 1.0},
        {"rank": 1, "team": "Alpha", "date": "2025-01-02", "barthag": .91,
         "adj_o": 121, "adj_d": 89, "adj_tempo": 71, "wab": 2.1},
    ])
    archive = _normalize_archive(raw)
    result = torvik_ratings_as_of(archive, "2025-01-02")
    assert set(result.team) == {"Alpha", "Beta"}
    assert result.torvik_snapshot_date.iloc[0] == pd.Timestamp("2025-01-01")
    assert result.loc[result.team == "Alpha", "torvik_adj_o"].iloc[0] == 120


def test_torvik_returns_empty_without_prior_snapshot():
    raw = pd.DataFrame([{"team": "Alpha", "date": "2025-01-02",
                         "adj_o": 120, "adj_d": 90, "adj_tempo": 70}])
    archive = _normalize_archive(raw)
    assert torvik_ratings_as_of(archive, "2025-01-02").empty


def test_torvik_requires_core_columns():
    with pytest.raises(ValueError):
        _normalize_archive(pd.DataFrame({"team": ["Alpha"], "date": ["2025-01-01"]}))


def test_archive_date_can_be_inferred_from_snapshot_filename(tmp_path):
    raw = pd.DataFrame([{"rank": 1, "team": "Alpha", "barthag": .9,
                         "adj_o": 120, "adj_d": 90, "adj_tempo": 70, "wab": 2.0}])
    raw.to_csv(tmp_path / "torvik_archive_20230403.csv", index=False)
    from src.torvik import load_torvik_archive
    archive = load_torvik_archive(tmp_path)
    assert archive.date.iloc[0] == pd.Timestamp("2023-04-03")
    assert archive.loc[0, "wab"] == 2.0


def test_legacy_undated_season_file_is_ignored(tmp_path):
    raw = pd.DataFrame([{"team": "Alpha", "adj_o": 120, "adj_d": 90, "adj_tempo": 70}])
    raw.to_csv(tmp_path / "torvik_archive_2023.csv", index=False)
    from src.torvik import load_torvik_archive
    assert load_torvik_archive(tmp_path).empty
