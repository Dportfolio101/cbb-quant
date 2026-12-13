import pytest

from src.torvik_hca import download_game_stats


def test_blocked_game_log_download_fails_fast_without_network():
    with pytest.raises(RuntimeError, match="No request was sent"):
        download_game_stats(start_year=2022, end_year=2027)
