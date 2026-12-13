import pandas as pd
import pytest

from src.torvik import normalize_current_torvik_frame, download_current_torvik_ratings


def test_manual_current_torvik_csv_normalizes_original_column_names():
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


def test_manual_current_torvik_csv_rejects_incomplete_file():
    raw = pd.DataFrame([{"team": "Connecticut", "adjoe": 121.2}])
    with pytest.raises(ValueError, match="adjusted defense"):
        normalize_current_torvik_frame(raw)


def test_current_automated_download_fails_fast_instead_of_retrying_403(tmp_path):
    with pytest.raises(RuntimeError, match="Upload the current-season"):
        download_current_torvik_ratings(2027, data_dir=tmp_path)


def test_full_jsonify_capture_export_keeps_latest_capture_per_team():
    raw = pd.DataFrame([
        {"team": "Connecticut", "capture_date": "2026-12-10",
         "captured_at": "2026-12-10T10:00:00Z",
         "adjusted_offensive_efficiency": 120.0,
         "adjusted_defensive_efficiency": 95.0,
         "adjusted_tempo": 68.0, "barthag": 0.95, "rank": 5},
        {"team": "Connecticut", "capture_date": "2026-12-12",
         "captured_at": "2026-12-12T10:00:00Z",
         "adjusted_offensive_efficiency": 122.0,
         "adjusted_defensive_efficiency": 93.0,
         "adjusted_tempo": 69.0, "barthag": 0.97, "rank": 2},
        {"team": "Duke", "capture_date": "2026-12-11",
         "captured_at": "2026-12-11T10:00:00Z",
         "adjusted_offensive_efficiency": 119.0,
         "adjusted_defensive_efficiency": 94.0,
         "adjusted_tempo": 70.0, "barthag": 0.96, "rank": 3},
    ])
    result = normalize_current_torvik_frame(raw)
    assert len(result) == 2
    uconn = result.loc[result.team == "Connecticut"].iloc[0]
    assert uconn.adj_o == 122.0
    assert uconn.adj_d == 93.0
    assert uconn.tempo == 69.0
    assert pd.Timestamp(uconn.as_of_date) == pd.Timestamp("2026-12-12T10:00:00Z")
