"""Run the prequential signed-margin residual-shape experiment."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.margin_shape_experiment import run_margin_shape_experiment


def main():
    source = Path("data/processed/walk_forward_predictions.csv")
    if not source.exists():
        raise SystemExit(f"Forecast file not found: {source}. Run scripts/run_backtest.py first.")
    forecasts = pd.read_csv(source)
    adjusted, metrics = run_margin_shape_experiment(forecasts)
    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)
    (output / "margin_shape_experiment.json").write_text(json.dumps(metrics, indent=2, default=str))
    adjusted.to_csv(output / "margin_shape_adjusted_forecasts.csv", index=False)
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
