"""Prequential residual-shape calibration experiment for spread forecasts.

Each calendar date is scored before any outcomes from that date are added.
Corrections are estimated separately by signed predicted-margin bucket and
venue, with recency weighting, effective-sample shrinkage, and a hard cap.
This is research-only and does not alter production projections.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = {"date", "pred_margin", "actual_margin", "neutral"}
DEFAULT_EDGES = (-np.inf, -15.0, -10.0, -6.0, -3.0, 0.0, 3.0, 6.0, 10.0, 15.0, np.inf)


def run_margin_shape_experiment(
    forecasts: pd.DataFrame,
    *,
    half_life_days: float = 730.0,
    prior_games: float = 200.0,
    max_adjustment: float = 3.0,
    bucket_edges: tuple[float, ...] = DEFAULT_EDGES,
    bootstrap_iterations: int = 2000,
    random_seed: int = 20261212,
) -> tuple[pd.DataFrame, dict]:
    """Apply prior-date-only residual corrections within margin/venue buckets."""
    missing = REQUIRED - set(forecasts.columns)
    if missing:
        raise ValueError("Margin-shape experiment requires: " + ", ".join(sorted(missing)))
    if half_life_days <= 0 or prior_games < 0 or max_adjustment < 0:
        raise ValueError("Half-life must be positive; prior and cap must be non-negative.")
    edges = np.asarray(bucket_edges, dtype=float)
    if len(edges) < 3 or not np.all(np.diff(edges) > 0):
        raise ValueError("bucket_edges must be strictly increasing with at least two buckets.")
    if not np.isneginf(edges[0]) or not np.isposinf(edges[-1]):
        raise ValueError("bucket_edges must cover the full range using -inf and +inf.")

    data = forecasts.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    for col in ("pred_margin", "actual_margin"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    if data["neutral"].dtype == object:
        data["neutral"] = data["neutral"].astype(str).str.strip().str.lower().isin(
            {"true", "1", "yes", "y"}
        )
    else:
        data["neutral"] = data["neutral"].fillna(True).astype(bool)
    data = data.dropna(subset=["date", "pred_margin", "actual_margin"]).copy()
    if data.empty:
        raise ValueError("No valid forecast rows available for margin-shape experiment.")
    data = data.sort_values(["date"] + (["game_id"] if "game_id" in data else [])).reset_index(drop=True)
    data["_bucket"] = np.searchsorted(edges[1:-1], data["pred_margin"].to_numpy(float), side="right")
    data["_venue"] = data["neutral"].astype(bool)

    # Each key stores sum(weight), sum(weight * residual), and sum(weight**2).
    stats: dict[tuple[bool, int], list[float]] = {}
    corrections = np.zeros(len(data), dtype=float)
    previous_date = None

    for game_date, indices in data.groupby("date", sort=True).indices.items():
        if previous_date is not None:
            elapsed = max((pd.Timestamp(game_date) - pd.Timestamp(previous_date)).days, 0)
            decay = 0.5 ** (elapsed / half_life_days)
            for values in stats.values():
                values[0] *= decay
                values[1] *= decay
                values[2] *= decay ** 2

        # Score every game on this date using the same pre-date information set.
        for index in indices:
            key = (bool(data.at[index, "_venue"]), int(data.at[index, "_bucket"]))
            values = stats.get(key)
            if values and values[0] > 0 and values[2] > 0:
                effective_n = values[0] ** 2 / values[2]
                mean_residual = values[1] / values[0]
                correction = mean_residual * effective_n / (effective_n + prior_games)
                corrections[index] = float(np.clip(correction, -max_adjustment, max_adjustment))

        # Update only after the complete slate has been scored.
        for index in indices:
            if not bool(data.at[index, "_venue"]) and not np.isfinite(data.at[index, "actual_margin"]):
                continue
            key = (bool(data.at[index, "_venue"]), int(data.at[index, "_bucket"]))
            values = stats.setdefault(key, [0.0, 0.0, 0.0])
            residual = float(data.at[index, "actual_margin"] - data.at[index, "pred_margin"])
            values[0] += 1.0
            values[1] += residual
            values[2] += 1.0

        previous_date = game_date

    data["margin_shape_adjustment"] = corrections
    data["adjusted_margin"] = data["pred_margin"].to_numpy(float) + corrections
    data["base_abs_error"] = np.abs(data["pred_margin"] - data["actual_margin"])
    data["adjusted_abs_error"] = np.abs(data["adjusted_margin"] - data["actual_margin"])
    data["mae_change"] = data["adjusted_abs_error"] - data["base_abs_error"]

    daily_change = data.groupby("date")["mae_change"].mean().to_numpy(float)
    ci = None
    if bootstrap_iterations > 0 and len(daily_change) > 1:
        rng = np.random.default_rng(random_seed)
        draws = rng.choice(daily_change, size=(bootstrap_iterations, len(daily_change)), replace=True)
        ci = [float(v) for v in np.quantile(draws.mean(axis=1), [0.025, 0.975])]

    season_start = data["date"].dt.year.where(data["date"].dt.month >= 7, data["date"].dt.year - 1)
    data["derived_season"] = season_start.astype(int).astype(str) + "-" + (season_start + 1).astype(int).astype(str).str[-2:]
    by_season = data.groupby("derived_season").agg(
        games=("base_abs_error", "size"),
        base_spread_mae=("base_abs_error", "mean"),
        adjusted_spread_mae=("adjusted_abs_error", "mean"),
        mean_adjustment=("margin_shape_adjustment", "mean"),
    ).reset_index()

    base_mae = float(data["base_abs_error"].mean())
    adjusted_mae = float(data["adjusted_abs_error"].mean())
    metrics = {
        "experiment": "prequential_signed_margin_bucket_residual",
        "games": int(len(data)),
        "dates": int(data["date"].nunique()),
        "date_start": str(data["date"].min().date()),
        "date_end": str(data["date"].max().date()),
        "base_spread_mae": base_mae,
        "adjusted_spread_mae": adjusted_mae,
        "spread_mae_change": adjusted_mae - base_mae,
        "relative_improvement_pct": 100.0 * (base_mae - adjusted_mae) / base_mae if base_mae else None,
        "date_cluster_bootstrap_95_ci_mae_change": ci,
        "mean_absolute_adjustment": float(np.abs(corrections).mean()),
        "max_absolute_adjustment_observed": float(np.abs(corrections).max()),
        "settings": {
            "half_life_days": half_life_days,
            "prior_games": prior_games,
            "max_adjustment": max_adjustment,
            "bucket_edges": [float(v) if np.isfinite(v) else str(v) for v in edges],
            "bootstrap_iterations": bootstrap_iterations,
            "random_seed": random_seed,
        },
        "by_season": by_season.to_dict(orient="records"),
        "guardrail": (
            "Research only. Corrections use strictly earlier calendar dates and "
            "hold out all same-date games together. This is not ROI, CLV, or proof "
            "of a sportsbook edge. Do not promote without same-sample market tests."
        ),
    }
    return data.drop(columns=["_bucket", "_venue"]), metrics
