import pandas as pd
import pytest

from src.margin_shape_experiment import run_margin_shape_experiment


def test_margin_shape_uses_only_prior_calendar_dates_and_holds_out_slate():
    frame = pd.DataFrame([
        {"date": "2026-01-01", "game_id": 1, "pred_margin": 5.0, "actual_margin": 10.0, "neutral": False},
        {"date": "2026-01-01", "game_id": 2, "pred_margin": 5.0, "actual_margin": 10.0, "neutral": False},
        {"date": "2026-01-02", "game_id": 3, "pred_margin": 5.0, "actual_margin": 10.0, "neutral": False},
    ])
    result, _ = run_margin_shape_experiment(
        frame, half_life_days=365, prior_games=0, max_adjustment=3,
        bootstrap_iterations=0,
    )
    assert result.loc[0, "margin_shape_adjustment"] == 0
    assert result.loc[1, "margin_shape_adjustment"] == 0
    assert result.loc[2, "margin_shape_adjustment"] == pytest.approx(3.0)


def test_margin_shape_keeps_neutral_and_non_neutral_history_separate():
    frame = pd.DataFrame([
        {"date": "2026-01-01", "pred_margin": 5.0, "actual_margin": 10.0, "neutral": False},
        {"date": "2026-01-02", "pred_margin": 5.0, "actual_margin": 0.0, "neutral": True},
    ])
    result, _ = run_margin_shape_experiment(
        frame, prior_games=0, max_adjustment=5, bootstrap_iterations=0,
    )
    assert result.loc[1, "margin_shape_adjustment"] == 0


def test_margin_shape_shrinks_and_caps_adjustments():
    frame = pd.DataFrame([
        {"date": f"2026-01-{day:02d}", "pred_margin": 5.0, "actual_margin": 25.0, "neutral": False}
        for day in range(1, 6)
    ] + [
        {"date": "2026-01-07", "pred_margin": 5.0, "actual_margin": 25.0, "neutral": False}
    ])
    result, metrics = run_margin_shape_experiment(
        frame, prior_games=1, max_adjustment=2, bootstrap_iterations=100,
    )
    assert result.iloc[-1].margin_shape_adjustment == pytest.approx(2.0)
    assert metrics["date_cluster_bootstrap_95_ci_mae_change"] is not None


def test_margin_shape_rejects_invalid_bucket_edges():
    frame = pd.DataFrame([
        {"date": "2026-01-01", "pred_margin": 1.0, "actual_margin": 2.0, "neutral": False}
    ])
    with pytest.raises(ValueError, match="bucket_edges"):
        run_margin_shape_experiment(frame, bucket_edges=(-10, 0, 10), bootstrap_iterations=0)
