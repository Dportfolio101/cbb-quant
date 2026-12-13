import io

import pandas as pd

from src.torvik import (
    _normalize_archive,
    download_cbbdata_torvik_archive,
    load_torvik_archive,
    torvik_ratings_as_of,
)


def test_cbbdata_archive_normalizes_daily_rating_fields():
    raw = pd.DataFrame([
        {
            "team": "Alpha", "date": "2025-01-01", "adj_o": 120,
            "adj_d": 90, "adj_t": 70, "barthag": 0.91,
            "t_rank": 1, "wab": 2.5,
        },
        {
            "team": "Beta", "date": "2025-01-01", "adj_o": 115,
            "adj_d": 95, "adj_t": 68, "barthag": 0.82,
            "t_rank": 2, "wab": 1.1,
        },
    ])
    archive = _normalize_archive(raw)
    assert {"team", "date", "adj_o", "adj_d", "tempo", "barthag", "rank", "wab"} <= set(archive)
    assert archive.loc[archive.team == "Alpha", "tempo"].iloc[0] == 70
    assert archive.loc[archive.team == "Alpha", "rank"].iloc[0] == 1


def test_cbbdata_archive_is_loaded_and_selected_strictly_pregame(tmp_path):
    raw = pd.DataFrame([
        {"team": "Alpha", "date": "2025-01-01", "adj_o": 120, "adj_d": 90, "adj_t": 70, "barthag": .9, "wab": 2},
        {"team": "Beta", "date": "2025-01-01", "adj_o": 115, "adj_d": 95, "adj_t": 68, "barthag": .8, "wab": 1},
        {"team": "Alpha", "date": "2025-01-02", "adj_o": 121, "adj_d": 89, "adj_t": 71, "barthag": .91, "wab": 2.1},
        {"team": "Beta", "date": "2025-01-02", "adj_o": 116, "adj_d": 94, "adj_t": 69, "barthag": .81, "wab": 1.1},
    ])
    raw.to_parquet(tmp_path / "cbbdata_torvik_archive.parquet", index=False)
    archive = load_torvik_archive(tmp_path)
    selected = torvik_ratings_as_of(archive, "2025-01-02")
    assert selected.torvik_snapshot_date.iloc[0] == pd.Timestamp("2025-01-01")
    assert selected.loc[selected.team == "Alpha", "torvik_adj_o"].iloc[0] == 120


def test_cbbdata_downloader_uses_server_key_and_caches_parquet(tmp_path):
    raw = pd.DataFrame([
        {"team": f"Team {i}", "date": "2025-01-01", "adj_o": 110 + i / 100,
         "adj_d": 100, "adj_t": 68, "barthag": .5, "wab": 0}
        for i in range(310)
    ])
    buffer = io.BytesIO()
    raw.to_parquet(buffer, index=False)

    class Response:
        content = buffer.getvalue()

        def raise_for_status(self):
            return None

    class Session:
        def get(self, url, params, headers, timeout):
            assert url.endswith("/api/torvik/ratings/archive")
            assert params == {"return_all": "true", "key": "test-secret"}
            return Response()

    frame, message = download_cbbdata_torvik_archive(
        api_key="test-secret", data_dir=tmp_path, session=Session()
    )
    assert len(frame) == 310
    assert "CBBData archive refreshed" in message
    assert (tmp_path / "cbbdata_torvik_archive.parquet").exists()


def test_cbbdata_downloader_skips_cleanly_without_key(tmp_path):
    frame, message = download_cbbdata_torvik_archive(api_key="", data_dir=tmp_path)
    assert frame is None
    assert "CBD_API_KEY" in message
    assert not (tmp_path / "cbbdata_torvik_archive.parquet").exists()
