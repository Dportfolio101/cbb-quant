import pandas as pd
from src.model import ratings_as_of, predict_matchup

def sample_games():
    rows = []
    for date, home, away, hp, ap in [
        ("2025-11-01", "Alpha", "Beta", 80, 70),
        ("2025-11-04", "Beta", "Gamma", 72, 68),
        ("2025-11-08", "Gamma", "Alpha", 65, 75),
        ("2025-11-12", "Alpha", "Gamma", 82, 66),
    ]:
        for team, opp, pts, opp_pts in [(home, away, hp, ap), (away, home, ap, hp)]:
            rows.append({"date": pd.Timestamp(date), "team": team, "opponent": opp, "points": pts,
                         "opp_points": opp_pts, "poss_est": 68.0})
    return pd.DataFrame(rows)

def test_cutoff_excludes_same_day_game():
    games = sample_games()
    ratings = ratings_as_of(games, "2025-11-08")
    assert ratings["games"].sum() == 4

def test_prediction_outputs_sane_scores_and_probabilities():
    ratings = ratings_as_of(sample_games(), "2025-11-20")
    pred = predict_matchup(ratings, "Beta", "Alpha")
    assert 45 <= pred["possessions"] <= 82
    assert 0 < pred["home_win_prob"] < 1
    assert abs(pred["home_win_prob"] + pred["away_win_prob"] - 1) < 1e-10
