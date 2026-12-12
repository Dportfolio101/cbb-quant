"""Leakage-safe expanding-season blend of model forecasts and market lines.

The blend is a research experiment only. Each test season's model/market
weight is optimized exclusively on earlier seasons and then frozen for the
entire held-out season. Market inputs must already be normalized to one row
per game with pregame timestamps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = {"date", "pred_margin", "actual_margin", "home_spread",
            "pred_total", "actual_total", "total"}


def _season_label(dates: pd.Series) -> pd.Series:
    start = dates.dt.year.where(dates.dt.month >= 7, dates.dt.year - 1)
    return start.astype(int).astype(str) + "-" + (start + 1).astype(int).astype(str).str[-2:]


def _best_weight(model: np.ndarray, market: np.ndarray, actual: np.ndarray,
                 grid: np.ndarray) -> tuple[float, float]:
    losses = [np.mean(np.abs(w * model + (1.0 - w) * market - actual)) for w in grid]
    best = int(np.argmin(losses))
    return float(grid[best]), float(losses[best])


def run_expanding_market_blend(
    matched: pd.DataFrame,
    *,
    min_train_games: int = 500,
    weight_step: float = 0.025,
) -> tuple[pd.DataFrame, dict]:
    """Tune model weight on past seasons; report strictly future-season results."""
    missing = REQUIRED - set(matched.columns)
    if missing:
        raise ValueError("Market blend requires: " + ", ".join(sorted(missing)))
    if min_train_games < 1 or not 0 < weight_step <= 1:
        raise ValueError("min_train_games must be positive and weight_step in (0, 1].")

    d = matched.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce", utc=True).dt.tz_convert(None)
    for col in ["pred_margin", "actual_margin", "home_spread", "pred_total", "actual_total", "total"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=list(REQUIRED)).copy()
    if d.empty:
        raise ValueError("No complete model/market rows for blend evaluation.")
    d["market_margin"] = -d["home_spread"]
    d["season"] = _season_label(d["date"])
    grid = np.unique(np.r_[np.arange(0.0, 1.0 + weight_step / 2, weight_step), 1.0])
    grid = grid[grid <= 1.0 + 1e-9]

    scored = []
    season_rows = []
    seasons = sorted(d.season.unique(), key=lambda x: int(x.split("-")[0]))
    for season in seasons:
        train = d[d.season < season]
        test = d[d.season == season].copy()
        if len(train) < min_train_games:
            continue
        spread_weight, train_spread_mae = _best_weight(
            train.pred_margin.to_numpy(float), train.market_margin.to_numpy(float),
            train.actual_margin.to_numpy(float), grid
        )
        total_weight, train_total_mae = _best_weight(
            train.pred_total.to_numpy(float), train.total.to_numpy(float),
            train.actual_total.to_numpy(float), grid
        )
        test["spread_model_weight"] = spread_weight
        test["total_model_weight"] = total_weight
        test["blend_margin"] = (
            spread_weight * test.pred_margin +
            (1.0 - spread_weight) * test.market_margin
        )
        test["blend_total"] = (
            total_weight * test.pred_total + (1.0 - total_weight) * test.total
        )
        scored.append(test)
        season_rows.append({
            "season": season, "train_games": int(len(train)),
            "test_games": int(len(test)),
            "spread_model_weight": spread_weight,
            "spread_market_weight": 1.0 - spread_weight,
            "train_blend_spread_mae": train_spread_mae,
            "test_model_spread_mae": float(np.abs(test.pred_margin-test.actual_margin).mean()),
            "test_market_spread_mae": float(np.abs(test.market_margin-test.actual_margin).mean()),
            "test_blend_spread_mae": float(np.abs(test.blend_margin-test.actual_margin).mean()),
            "total_model_weight": total_weight,
            "total_market_weight": 1.0 - total_weight,
            "train_blend_total_mae": train_total_mae,
            "test_model_total_mae": float(np.abs(test.pred_total-test.actual_total).mean()),
            "test_market_total_mae": float(np.abs(test.total-test.actual_total).mean()),
            "test_blend_total_mae": float(np.abs(test.blend_total-test.actual_total).mean()),
        })

    if not scored:
        raise ValueError(
            f"No held-out seasons: need at least {min_train_games} matched games "
            "from earlier seasons before a test season."
        )
    result = pd.concat(scored, ignore_index=True)
    summary = {
        "experiment": "expanding_season_market_blend",
        "evaluation": "each season weight fitted only on all strictly earlier seasons",
        "matched_out_of_sample_games": int(len(result)),
        "first_test_season": str(result.season.min()),
        "last_test_season": str(result.season.max()),
        "spread": {
            "model_mae": float(np.abs(result.pred_margin-result.actual_margin).mean()),
            "market_mae": float(np.abs(result.market_margin-result.actual_margin).mean()),
            "blend_mae": float(np.abs(result.blend_margin-result.actual_margin).mean()),
            "mean_model_weight": float(result.spread_model_weight.mean()),
        },
        "total": {
            "model_mae": float(np.abs(result.pred_total-result.actual_total).mean()),
            "market_mae": float(np.abs(result.total-result.actual_total).mean()),
            "blend_mae": float(np.abs(result.blend_total-result.actual_total).mean()),
            "mean_model_weight": float(result.total_model_weight.mean()),
        },
        "weight_grid_step": weight_step,
        "minimum_prior_training_games": min_train_games,
        "season_results": season_rows,
        "guardrail": (
            "Research only. Weights are frozen within each held-out season and "
            "selected using earlier seasons only. This is not ROI, CLV, or proof "
            "of an exploitable edge. Market source may be latest_pregame, not "
            "a verified closing line."
        ),
    }
    return result, summary
