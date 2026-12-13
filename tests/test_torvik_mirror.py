import pandas as pd

from src import torvik


def test_public_mirror_normalizes_daily_rating_columns():
    raw = pd.DataFrame([
        {"team": "Connecticut", "date": "2026-12-10", "adj_oe": 121.2,
         "adj_de": 94.1, "adj_tempo": 68.7, "barthag": 0.97},
    ])
    result = torvik._mirror_ratings_to_archive(raw)
    assert result.loc[0, "adj_o"] == 121.2
    assert result.loc[0, "adj_d"] == 94.1
    assert result.loc[0, "tempo"] == 68.7
    assert pd.Timestamp(result.loc[0, "date"]) == pd.Timestamp("2026-12-10")


def test_public_mirror_archive_downloader_writes_dated_snapshots(tmp_path, monkeypatch):
    raw = pd.DataFrame([
        {"team": "Connecticut", "date": "2026-12-10", "adj_oe": 121.2,
         "adj_de": 94.1, "adj_tempo": 68.7, "barthag": 0.97},
        {"team": "Duke", "date": "2026-12-10", "adj_oe": 119.2,
         "adj_de": 95.1, "adj_tempo": 69.7, "barthag": 0.95},
        {"team": "Connecticut", "date": "2026-12-11", "adj_oe": 121.5,
         "adj_de": 93.9, "adj_tempo": 68.6, "barthag": 0.98},
    ])
    monkeypatch.setattr(torvik, "_read_mirror_parquet", lambda url, session=None: raw.copy())
    files, missing = torvik.download_torvik_archives(
        start_year=2027, end_year=2027, data_dir=tmp_path
    )
    assert sorted(files) == ["torvik_archive_20261210.csv", "torvik_archive_20261211.csv"]
    assert missing == []
    archive = torvik.load_torvik_archive(tmp_path)
    assert len(archive) == 3
    as_of = torvik.torvik_ratings_as_of(archive, "2026-12-11")
    assert set(as_of.team) == {"Connecticut", "Duke"}
    assert pd.Timestamp(as_of.torvik_snapshot_date.iloc[0]) == pd.Timestamp("2026-12-10")


def test_current_ratings_downloader_uses_public_parquet_mirror(tmp_path, monkeypatch):
    raw = pd.DataFrame([
        {"team": "Connecticut", "adj_oe": 121.2, "adj_de": 94.1,
         "adj_tempo": 68.7, "barthag": 0.97, "barthag_rk": 1},
    ])
    requested = []
    def fake_read(url, session=None):
        requested.append(url)
        return raw.copy()
    monkeypatch.setattr(torvik, "_read_mirror_parquet", fake_read)
    filename = torvik.download_current_torvik_ratings(2027, data_dir=tmp_path)
    assert filename == "torvik_current_2027.csv"
    assert "basketball-data.billmill.org/ncaam/torvik/team_results/season=2027/data.parquet" in requested[0]
    loaded = torvik.load_current_torvik_ratings(2027, data_dir=tmp_path)
    assert loaded.loc[0, "adj_o"] == 121.2
    assert loaded.loc[0, "adj_d"] == 94.1
    assert loaded.loc[0, "tempo"] == 68.7
