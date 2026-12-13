import pandas as pd
from src.torvik_backtest import evaluate_torvik_backtest


def _team_games():
    return pd.DataFrame([
        {"game_id":"g1","date":pd.Timestamp("2023-01-10"),"team":"Alpha University","opponent":"Beta",
         "points":75,"opp_points":70,"poss_est":68,"is_home":True,"is_away":False,"neutral_site":False},
        {"game_id":"g1","date":pd.Timestamp("2023-01-10"),"team":"Beta","opponent":"Alpha University",
         "points":70,"opp_points":75,"poss_est":68,"is_home":False,"is_away":True,"neutral_site":False},
    ])


def test_torvik_backtest_uses_strictly_prior_snapshot_and_matches_names():
    archive = pd.DataFrame([
        {"date":pd.Timestamp("2023-01-09"),"team":"Alpha","adj_o":110,"adj_d":95,"tempo":68},
        {"date":pd.Timestamp("2023-01-09"),"team":"Beta","adj_o":105,"adj_d":100,"tempo":70},
        {"date":pd.Timestamp("2023-01-10"),"team":"Alpha","adj_o":130,"adj_d":80,"tempo":75},
        {"date":pd.Timestamp("2023-01-10"),"team":"Beta","adj_o":130,"adj_d":80,"tempo":75},
    ])
    forecasts, metrics = evaluate_torvik_backtest(_team_games(), archive)
    assert len(forecasts) == 1
    assert forecasts.torvik_snapshot_date.iloc[0] == pd.Timestamp("2023-01-09")
    assert metrics["coverage_pct"] == 100


def test_torvik_backtest_reports_unmatched_teams():
    archive = pd.DataFrame([
        {"date":pd.Timestamp("2023-01-09"),"team":"Other","adj_o":110,"adj_d":95,"tempo":68},
        {"date":pd.Timestamp("2023-01-10"),"team":"Other","adj_o":110,"adj_d":95,"tempo":68}
    ])
    forecasts, metrics = evaluate_torvik_backtest(_team_games(), archive)
    assert forecasts.empty
    assert metrics["games_with_unmatched_team_names"] == 1


def test_torvik_benchmark_does_not_extrapolate_beyond_archive_end():
    games = _team_games()
    games["date"] = pd.Timestamp("2024-01-10")
    archive = pd.DataFrame([
        {"date":pd.Timestamp("2023-04-03"),"team":"Alpha","adj_o":110,"adj_d":95,"tempo":68},
        {"date":pd.Timestamp("2023-04-03"),"team":"Beta","adj_o":105,"adj_d":100,"tempo":70},
    ])
    forecasts, metrics = evaluate_torvik_backtest(games, archive)
    assert forecasts.empty
    assert "archive coverage window" in metrics["error"]
