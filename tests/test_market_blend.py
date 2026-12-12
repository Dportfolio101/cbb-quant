import pandas as pd
import pytest

from src.market_blend import run_expanding_market_blend


def test_expanding_blend_uses_only_prior_seasons_and_can_select_market():
    rows = []
    # In the first season, model forecasts are deliberately poor. In the next
    # season, market lines remain accurate, so prior-only tuning should select
    # a market-heavy blend without looking at the test outcomes.
    for date in pd.date_range("2022-11-01", periods=40, freq="D"):
        rows.append({
            "date": date, "pred_margin": 10.0, "actual_margin": 0.0,
            "home_spread": 0.0, "pred_total": 150.0, "actual_total": 140.0,
            "total": 140.0,
        })
    for date in pd.date_range("2023-11-01", periods=20, freq="D"):
        rows.append({
            "date": date, "pred_margin": 10.0, "actual_margin": 0.0,
            "home_spread": 0.0, "pred_total": 150.0, "actual_total": 140.0,
            "total": 140.0,
        })
    result, metrics = run_expanding_market_blend(
        pd.DataFrame(rows), min_train_games=30, weight_step=0.05
    )
    assert set(result.season) == {"2023-24"}
    assert result.spread_model_weight.iloc[0] == pytest.approx(0.0)
    assert metrics["spread"]["blend_mae"] == pytest.approx(0.0)
    assert metrics["total"]["blend_mae"] == pytest.approx(0.0)


def test_expanding_blend_rejects_missing_fields():
    with pytest.raises(ValueError, match="Market blend requires"):
        run_expanding_market_blend(pd.DataFrame({"date": ["2023-11-01"]}))
