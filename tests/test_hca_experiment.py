import pandas as pd
import pytest

from src.hca_experiment import run_team_hca_residual_experiment


def test_hca_experiment_holds_out_entire_same_date_slate():
    forecasts = pd.DataFrame([
        {"date": "2025-11-01", "home": "A", "neutral": False, "pred_margin": 0, "actual_margin": 10},
        {"date": "2025-11-01", "home": "A", "neutral": False, "pred_margin": 0, "actual_margin": 0},
        {"date": "2025-11-02", "home": "A", "neutral": False, "pred_margin": 0, "actual_margin": 0},
    ])
    adjusted, metrics = run_team_hca_residual_experiment(
        forecasts, bootstrap_iterations=0
    )
    assert adjusted.iloc[0].total_hca_residual_adjustment == 0
    assert adjusted.iloc[1].total_hca_residual_adjustment == 0
    assert adjusted.iloc[2].total_hca_residual_adjustment > 0
    assert metrics["games"] == 3


def test_neutral_games_never_receive_home_court_adjustment():
    forecasts = pd.DataFrame([
        {"date": "2025-11-01", "home": "A", "neutral": False, "pred_margin": 0, "actual_margin": 10},
        {"date": "2025-11-02", "home": "A", "neutral": True, "pred_margin": 0, "actual_margin": 5},
    ])
    adjusted, _ = run_team_hca_residual_experiment(
        forecasts, bootstrap_iterations=0
    )
    assert adjusted.iloc[1].total_hca_residual_adjustment == 0


def test_team_adjustment_is_capped_and_metrics_are_reproducible():
    forecasts = pd.DataFrame([
        {"date": "2025-11-01", "home": "A", "neutral": False, "pred_margin": 0, "actual_margin": 30},
        {"date": "2025-11-01", "home": "B", "neutral": False, "pred_margin": 0, "actual_margin": -30},
        {"date": "2025-11-02", "home": "A", "neutral": False, "pred_margin": 0, "actual_margin": 0},
    ])
    adjusted, metrics = run_team_hca_residual_experiment(
        forecasts, max_team_adjustment=0.25, bootstrap_iterations=100
    )
    assert 0 < abs(adjusted.iloc[2].team_hca_residual_adjustment) <= 0.25
    assert metrics["date_cluster_bootstrap_95_ci_mae_change"] is not None


def test_hca_experiment_rejects_missing_columns():
    with pytest.raises(ValueError, match="HCA experiment requires"):
        run_team_hca_residual_experiment(pd.DataFrame({"date": ["2025-11-01"]}))
