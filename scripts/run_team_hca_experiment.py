"""Run the prequential team-specific HCA residual experiment."""
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.hca_experiment import run_team_hca_residual_experiment
from src.model import MARGIN_SD_PROVISIONAL


def main():
    source = Path("data/processed/walk_forward_predictions.csv")
    if not source.exists():
        raise SystemExit(
            f"Forecast file not found: {source}. Run scripts/run_backtest.py first."
        )
    forecasts = pd.read_csv(source)
    adjusted, metrics = run_team_hca_residual_experiment(forecasts)

    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)
    (output / "team_hca_residual_experiment.json").write_text(
        json.dumps(metrics, indent=2, default=str)
    )
    adjusted.groupby("derived_season").agg(
        games=("base_spread_abs_error", "size"),
        base_spread_mae=("base_spread_abs_error", "mean"),
        team_hca_spread_mae=("team_hca_spread_abs_error", "mean"),
        mean_adjustment=("total_hca_residual_adjustment", "mean"),
    ).reset_index().to_csv(
        output / "team_hca_residual_by_season.csv", index=False
    )

    # Produce a separate forecast file so the same matched market sample can
    # benchmark the HCA experiment without replacing the default forecasts.
    market_forecasts = adjusted.copy()
    market_forecasts["pred_margin"] = market_forecasts["team_hca_adjusted_margin"]
    market_forecasts["margin_error"] = (
        market_forecasts["pred_margin"] - market_forecasts["actual_margin"]
    )
    if {"pred_home", "pred_away"}.issubset(market_forecasts.columns):
        correction = market_forecasts["total_hca_residual_adjustment"]
        market_forecasts["pred_home"] = market_forecasts["pred_home"] + correction / 2
        market_forecasts["pred_away"] = market_forecasts["pred_away"] - correction / 2
    if "home_win_prob" in market_forecasts.columns:
        sd = float(MARGIN_SD_PROVISIONAL)
        market_forecasts["home_win_prob"] = market_forecasts["pred_margin"].map(
            lambda margin: 0.5 * (1.0 + math.erf(float(margin) / (sd * math.sqrt(2.0))))
        )
    # Do not pass baseline-only calibrated fields into the HCA market comparison.
    market_forecasts = market_forecasts.drop(
        columns=["calibrated_home_win_prob", "calibrated_margin",
                 "calibrated_margin_error"], errors="ignore"
    )
    market_forecast_path = output / "team_hca_adjusted_forecasts.csv"
    market_forecasts.to_csv(market_forecast_path, index=False)
    metrics["market_comparison_forecasts"] = str(market_forecast_path)

    (output / "team_hca_residual_experiment.json").write_text(
        json.dumps(metrics, indent=2, default=str)
    )
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
