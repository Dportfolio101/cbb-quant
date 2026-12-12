"""Leakage-safe, expanding-window probability calibration diagnostics."""
import numpy as np


def rolling_margin_sd(residuals, weights=None, prior_sd=11.5, prior_strength=200.0,
                      min_sd=6.0, max_sd=20.0):
    """Estimate RMS margin-error scale from strictly prior observations.

    Optional recency weights are supplied by the walk-forward caller. The
    estimate is shrunk toward the provisional prior variance to avoid
    overreacting to a small number of early-season games.
    """
    if prior_sd <= 0 or prior_strength < 0 or min_sd <= 0 or max_sd < min_sd:
        raise ValueError("Invalid scale or shrinkage parameters.")
    if residuals is None:
        return float(prior_sd)
    values = np.asarray(list(residuals), dtype=float)
    if weights is None:
        weight_values = np.ones(values.size, dtype=float)
    else:
        weight_values = np.asarray(list(weights), dtype=float)
        if weight_values.size != values.size or not np.isfinite(weight_values).all() or (weight_values < 0).any():
            raise ValueError("Weights must be finite, nonnegative, and match residuals.")
    valid = np.isfinite(values) & np.isfinite(weight_values)
    values, weight_values = values[valid], weight_values[valid]
    total_weight = float(weight_values.sum())
    squared_weight = float(np.square(weight_values).sum())
    if values.size == 0 or total_weight <= 0 or squared_weight <= 0:
        return float(prior_sd)
    observed_mse = float(np.average(np.square(values), weights=weight_values))
    effective_n = total_weight ** 2 / squared_weight
    shrink = effective_n / (effective_n + float(prior_strength))
    variance = shrink * observed_mse + (1.0 - shrink) * float(prior_sd) ** 2
    return float(np.clip(np.sqrt(max(variance, 0.0)), min_sd, max_sd))
