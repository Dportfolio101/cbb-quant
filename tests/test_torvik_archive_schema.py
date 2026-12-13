import pandas as pd
from src.torvik import _normalize_archive, torvik_ratings_as_of


def test_public_dated_archive_without_tempo_is_still_loaded():
    raw = pd.DataFrame([
        {"rk": 1, "team": "Gonzaga", "adj_o": 118.5, "adj_d": 90.9,
         "barthag": 0.9547, "wab": 0, "date": "2022-11-06"},
        {"rk": 2, "team": "Baylor", "adj_o": 115.1, "adj_d": 91.4,
         "barthag": 0.9338, "wab": 0, "date": "2022-11-06"},
    ])
    archive = _normalize_archive(raw)
    assert len(archive) == 2
    assert archive["tempo"].isna().all()
    asof = torvik_ratings_as_of(archive, "2022-11-07")
    assert len(asof) == 2
    assert asof["torvik_adj_o"].notna().all()
    assert asof["torvik_tempo"].isna().all()


def test_torvik_archive_still_requires_adjusted_efficiencies():
    import pytest
    raw = pd.DataFrame([{"team": "Gonzaga", "date": "2022-11-06", "adj_o": 118.5}])
    with pytest.raises(ValueError, match="adj_d"):
        _normalize_archive(raw)
