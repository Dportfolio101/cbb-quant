import pandas as pd
import pytest

from src.torvik_features import merge_torvik_features
from src.model import predict_matchup


def sample_ratings():
    return pd.DataFrame([
        {"team": "North Carolina", "off_adj": 110.0, "def_adj": 95.0, "pace": 70.0, "games": 10},
        {"team": "Duke", "off_adj": 108.0, "def_adj": 96.0, "pace": 68.0, "games": 10},
    ])


def sample_torvik():
    return pd.DataFrame([
        {"team": "North Carolina", "torvik_adj_o": 115.0, "torvik_adj_d": 92.0, "torvik_tempo": 72.0},
        {"team": "Duke", "torvik_adj_o": 112.0, "torvik_adj_d": 94.0, "torvik_tempo": 69.0},
    ])


def test_torvik_features_blend_with_internal_ratings():
    merged = merge_torvik_features(sample_ratings(), sample_torvik(), blend=0.25)
    unc = merged.set_index("team")
    assert unc.loc["North Carolina", "off_adj_model"] == pytest.approx(111.25)
    assert unc.loc["North Carolina", "def_adj_model"] == pytest.approx(94.25)
    assert unc.loc["North Carolina", "pace_model"] == pytest.approx(70.5)
    assert unc.torvik_matched.all()


def test_torvik_prediction_is_used_only_when_both_teams_match():
    ratings = merge_torvik_features(sample_ratings(), sample_torvik())
    forecast = predict_matchup(ratings, "Duke", "North Carolina")
    assert forecast["torvik_model_used"] is True
    assert forecast["torvik_blend_weight"] == pytest.approx(0.25)


def test_unmatched_team_falls_back_to_internal_ratings():
    torvik = sample_torvik().iloc[:1].copy()
    ratings = merge_torvik_features(sample_ratings(), torvik)
    forecast = predict_matchup(ratings, "Duke", "North Carolina")
    assert forecast["torvik_model_used"] is False


def test_ambiguous_normalized_torvik_team_names_are_rejected():
    torvik = pd.concat([sample_torvik(), sample_torvik().iloc[[0]]], ignore_index=True)
    merged = merge_torvik_features(sample_ratings(), torvik)
    assert not merged.torvik_matched.any()


def test_invalid_torvik_blend_is_rejected():
    with pytest.raises(ValueError):
        merge_torvik_features(sample_ratings(), sample_torvik(), blend=1.5)
