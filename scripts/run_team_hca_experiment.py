"""Run the prequential team-specific HCA residual experiment."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.hca_experiment import run_team_hca_residual_experiment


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
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
