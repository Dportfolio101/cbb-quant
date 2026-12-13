import pandas as pd
import pytest

from scripts.run_model_grid import score


def test_grid_scores_torvik_blend_errors_not_baseline_errors():
    frame = pd.DataFrame({
        "torvik_model_used": [True, True, False],
        "torvik_margin_error": [2.0, -4.0, 99.0],
        "torvik_total_error": [-1.0, 3.0, 99.0],
        # Deliberately different baseline errors: these must not drive grid selection.
        "margin_error": [100.0, 100.0, 0.0],
        "total_error": [100.0, 100.0, 0.0],
    })

    result = score(frame)

    assert result["games"] == 2
    assert result["spread_mae"] == pytest.approx(3.0)
    assert result["total_mae"] == pytest.approx(2.0)


def test_grid_returns_empty_metrics_without_torvik_coverage():
    frame = pd.DataFrame({
        "torvik_model_used": [False],
        "torvik_margin_error": [1.0],
        "torvik_total_error": [2.0],
    })

    assert score(frame) == {
        "games": 0,
        "spread_mae": None,
        "total_mae": None,
    }
