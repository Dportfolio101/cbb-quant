"""Prequential, team-specific home-court residual experiment.

This is a diagnostic layer, not a production projection change. Each slate is
adjusted only with completed non-neutral games from earlier calendar dates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = {"date", "home", "neutral", "pred_margin", "actual_margin"}


def run_team_hca_residual_experiment(
    forecasts: pd.DataFrame,
    *,
    half_life_days: float = 365.0,
    global_prior_games: float = 100.0,
    team_prior_games: float = 30.0,
    max_team_adjustment: float = 3.0,
    bootstrap_iterations: int = 2000,
    random_seed: int = 20261212,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate prior-only global + team-specific home residual adjustments."""
    missing = REQUIRED - set(forecasts.columns)
    if missing:
        raise ValueError("HCA experiment requires: " + ", ".join(sorted(missing)))
    if half_life_days <= 0 or global_prior_games < 0 or team_prior_games < 0:
        raise ValueError("Half-life must be positive and prior strengths non-negative.")
    if max_team_adjustment < 0 or bootstrap_iterations < 0:
        raise ValueError("Adjustment cap and bootstrap iterations must be non-negative.")

    data = forecasts.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    data = data.dropna(subset=["date", "home", "pred_margin", "actual_margin"]).copy()
    if data.empty:
        raise ValueError("No valid forecast rows available for HCA experiment.")
    if data["neutral"].dtype == object:
        data["neutral"] = data["neutral"].astype(str).str.strip().str.lower().isin(
            {"true", "1", "yes", "y"}
        )
    else:
        data["neutral"] = data["neutral"].fillna(True).astype(bool)
    data["pred_margin"] = pd.to_numeric(data["pred_margin"], errors="coerce")
    data["actual_margin"] = pd.to_numeric(data["actual_margin"], errors="coerce")
    data = data.dropna(subset=["pred_margin", "actual_margin"])
    data = data.sort_values(["date"] + (["game_id"] if "game_id" in data else [])).reset_index(drop=True)

    global_weight = 0.0
    global_weighted_residual = 0.0
    global_squared_weight = 0.0
    team_stats: dict[str, list[float]] = {}
    previous_date = None
    output_rows = []

    for game_date, slate in data.groupby("date", sort=True):
        if previous_date is not None:
            elapsed = max((game_date - previous_date).days, 0)
            decay = 2.0 ** (-elapsed / half_life_days)
            global_weight *= decay
            global_weighted_residual *= decay
            global_squared_weight *= decay ** 2
            for stats in team_stats.values():
                stats[0] *= decay
                stats[1] *= decay
                stats[2] *= decay ** 2

        global_effective_n = (
            global_weight ** 2 / global_squared_weight
            if global_squared_weight > 0 else 0.0
        )
        global_mean = (
            global_weighted_residual / global_weight
            if global_weight > 0 else 0.0
        )
        global_adjustment = (
            global_mean * global_effective_n /
            (global_effective_n + global_prior_games)
            if global_effective_n > 0 else 0.0
        )

        for row in slate.itertuples(index=False):
            team_adjustment = 0.0
            correction = 0.0
            if not bool(row.neutral):
                stats = team_stats.get(str(row.home), [0.0, 0.0, 0.0])
                team_effective_n = (
                    stats[0] ** 2 / stats[2] if stats[2] > 0 else 0.0
                )
                team_mean = (
                    stats[1] / stats[0] if stats[0] > 0 else global_mean
                )
                if team_effective_n > 0:
                    team_adjustment = (
                        (team_mean - global_mean) * team_effective_n /
                        (team_effective_n + team_prior_games)
                    )
                team_adjustment = float(np.clip(
                    team_adjustment, -max_team_adjustment, max_team_adjustment
                ))
                correction = float(global_adjustment + team_adjustment)

            record = row._asdict()
            record["global_hca_residual_adjustment"] = float(global_adjustment) if not bool(row.neutral) else 0.0
            record["team_hca_residual_adjustment"] = team_adjustment
            record["total_hca_residual_adjustment"] = correction
            record["team_hca_adjusted_margin"] = float(row.pred_margin) + correction
            record["base_spread_abs_error"] = abs(float(row.pred_margin) - float(row.actual_margin))
            record["team_hca_spread_abs_error"] = abs(
                float(row.pred_margin) + correction - float(row.actual_margin)
            )
            output_rows.append(record)

        # Add the entire slate only after all its forecasts have been scored.
        # A result from an earlier tip on the same date cannot leak into another.
        for row in slate.itertuples(index=False):
            if bool(row.neutral):
                continue
            residual = float(row.actual_margin) - float(row.pred_margin)
            global_weight += 1.0
            global_weighted_residual += residual
            global_squared_weight += 1.0
            stats = team_stats.setdefault(str(row.home), [0.0, 0.0, 0.0])
            stats[0] += 1.0
            stats[1] += residual
            stats[2] += 1.0

        previous_date = game_date

    result = pd.DataFrame(output_rows)
    differences = (
        result["team_hca_spread_abs_error"] - result["base_spread_abs_error"]
    )
    base_mae = float(result["base_spread_abs_error"].mean())
    adjusted_mae = float(result["team_hca_spread_abs_error"].mean())

    daily_differences = differences.groupby(result["date"]).mean().to_numpy()
    ci_low = ci_high = None
    if bootstrap_iterations and len(daily_differences) > 1:
        rng = np.random.default_rng(random_seed)
        samples = rng.choice(
            daily_differences,
            size=(bootstrap_iterations, len(daily_differences)),
            replace=True,
        ).mean(axis=1)
        ci_low, ci_high = np.quantile(samples, [0.025, 0.975]).tolist()

    season_start = result["date"].dt.year.where(
        result["date"].dt.month >= 7, result["date"].dt.year - 1
    )
    result["derived_season"] = (
        season_start.astype(int).astype(str) + "-" +
        (season_start + 1).astype(int).astype(str).str[-2:]
    )
    by_season = result.groupby("derived_season").agg(
        games=("base_spread_abs_error", "size"),
        base_spread_mae=("base_spread_abs_error", "mean"),
        team_hca_spread_mae=("team_hca_spread_abs_error", "mean"),
        mean_adjustment=("total_hca_residual_adjustment", "mean"),
    ).reset_index()
    metrics = {
        "experiment": "prequential_team_specific_home_residual",
        "games": int(len(result)),
        "dates": int(result["date"].nunique()),
        "date_start": str(result["date"].min().date()),
        "date_end": str(result["date"].max().date()),
        "base_spread_mae": base_mae,
        "team_hca_spread_mae": adjusted_mae,
        "spread_mae_change": adjusted_mae - base_mae,
        "relative_improvement_pct": (
            100.0 * (base_mae - adjusted_mae) / base_mae if base_mae else None
        ),
        "mean_adjustment_points": float(result["total_hca_residual_adjustment"].mean()),
        "non_neutral_games": int((~result["neutral"]).sum()),
        "neutral_games": int(result["neutral"].sum()),
        "date_cluster_bootstrap_95_ci_mae_change": (
            [float(ci_low), float(ci_high)] if ci_low is not None else None
        ),
        "settings": {
            "half_life_days": half_life_days,
            "global_prior_games": global_prior_games,
            "team_prior_games": team_prior_games,
            "max_team_adjustment_points": max_team_adjustment,
            "bootstrap_iterations": bootstrap_iterations,
            "random_seed": random_seed,
        },
        "guardrail": (
            "Experimental only. All residuals are from earlier calendar dates; "
            "same-date games are held out together. This is not a production "
            "parameter change and does not establish betting ROI or CLV."
        ),
        "by_season": by_season.to_dict(orient="records"),
    }
    return result, metrics
