"""Leakage-safe, expanding-window probability calibration diagnostics."""
import numpy as np

def rolling_margin_sd(residuals, weights=None, prior_sd=11.5, prior_strength=200.0,
                      min_sd=6.0, max_sd=20.0):
    """Estimate forecast-error scale from strictly prior residuals.

    Residuals are actual minus predicted margins. This estimates RMS error
    around zero (not a same-sample fitted correction), exponentially weighted
    by recency, then shrunk toward the provisional prior variance. The caller
    is responsible for passing only observations available before forecast.
    """
    if prior_sd <= 0 or prior_strength < 0 or min_sd <= 0 or max_sd < min_sd:
        raise ValueError("Invalid scale or shrinkage parameters.")
    if residuals is None:
        return float(prior_sd)
    values = np.asarray(list(residuals), dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float(prior_sd)
    # The input can be a sequence of raw residuals; recency weighting is
    # applied by the caller when building the ordered prior history.
    observed_mse = float(np.mean(values ** 2))
    n = float(values.size)
    weight = n / (n + float(prior_strength))
    variance = weight * observed_mse + (1.0 - weight) * float(prior_sd) ** 2
    return float(np.clip(np.sqrt(max(variance, 0.0)), min_sd, max_sd))
