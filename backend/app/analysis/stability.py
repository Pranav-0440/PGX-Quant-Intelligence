"""Parameter perturbation stability analysis and 2D parameter sensitivity heatmap."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.engine.portfolio import EngineConfig
from app.engine.runner import run_backtest
from app.strategies.base import StrategyFilters
from app.strategies.builtins import STRATEGY_REGISTRY, create_strategy


def analyze_parameter_stability(
    df: pd.DataFrame,
    strategy_name: str,
    params: dict[str, Any],
    cfg: EngineConfig,
    timeframe: str = "1h",
    perturbations: tuple[float, ...] = (-0.20, -0.10, 0.10, 0.20),
    filters: StrategyFilters | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Perturb tunable numeric parameters +/-10-20% to measure plateau stability vs lucky spikes."""
    strat_cls = STRATEGY_REGISTRY[strategy_name]
    schema = strat_cls.param_schema()
    base_strat = create_strategy(strategy_name, params=params, filters=filters)
    resolved = dict(base_strat.params)
    base_res = run_backtest(df, base_strat, cfg, timeframe=timeframe)
    base_sharpe = float(base_res.metrics["sharpe"])

    neighbors: list[dict[str, Any]] = []
    seen_configs: set[tuple[tuple[str, Any], ...]] = {tuple(sorted(resolved.items()))}

    for k, val in resolved.items():
        spec = schema.get(k)
        if spec is None or spec.type not in {"int", "float"}:
            continue
        if isinstance(val, bool) or val == 0:
            continue

        for frac in perturbations:
            raw = float(val) * (1.0 + frac)
            cand_val: int | float = int(round(raw)) if spec.type == "int" else round(raw, 6)
            if spec.min is not None:
                cand_val = int(max(spec.min, cand_val)) if spec.type == "int" else max(float(spec.min), float(cand_val))
            if spec.max is not None:
                cand_val = int(min(spec.max, cand_val)) if spec.type == "int" else min(float(spec.max), float(cand_val))

            cand = {**resolved, k: cand_val}
            key_sig = tuple(sorted(cand.items()))
            if key_sig in seen_configs:
                continue
            try:
                s = create_strategy(strategy_name, params=cand, filters=filters)
            except ValueError:
                continue
            seen_configs.add(key_sig)
            res = run_backtest(df, s, cfg, timeframe=timeframe)
            neighbors.append(
                {
                    "param": k,
                    "perturbation": frac,
                    "value": cand_val,
                    "sharpe": float(res.metrics["sharpe"]),
                    "total_return": float(res.metrics["total_return"]),
                    "max_drawdown": float(res.metrics["max_drawdown"]),
                    "trade_count": int(res.metrics["trade_count"]),
                }
            )

    if not neighbors:
        return {
            "score": 50.0,
            "neighbor_count": 0,
            "param_neighbors_profitable_pct": 0.0,
            "neighbor_sharpe_median": base_sharpe,
            "neighbor_sharpe_iqr": 0.0,
            "neighbor_sharpe_std": 0.0,
            "neighbors": [],
            "explanation": "No perturbable numeric parameters found for neighbor stability check.",
        }

    sharpes = np.array([n["sharpe"] for n in neighbors], dtype=float)
    returns = np.array([n["total_return"] for n in neighbors], dtype=float)
    profitable_pct = float(np.mean((returns > 0.0) & (sharpes > 0.0)))
    q25, q50, q75 = np.percentile(sharpes, [25.0, 50.0, 75.0])
    iqr = float(q75 - q25)
    std = float(np.std(sharpes))

    # Score combines share of profitable neighbors (70%) and plateau retention/tight dispersion (30%)
    disp_penalty = min(1.0, iqr / max(0.5, abs(base_sharpe) + 0.5))
    plateau_ratio = (float(q50) / base_sharpe) if base_sharpe > 1e-6 else (1.0 if q50 > 0 else 0.0)
    retention_component = float(np.clip(plateau_ratio, 0.0, 1.0))
    raw_score = 100.0 * (0.65 * profitable_pct + 0.20 * retention_component + 0.15 * (1.0 - disp_penalty))
    score = float(np.clip(raw_score, 0.0, 100.0))

    explanation = (
        f"{profitable_pct * 100:.1f}% of {len(neighbors)} parameter neighbors (±10-20%) stayed profitable "
        f"(median neighbor Sharpe {q50:.2f}, IQR {iqr:.2f} vs base Sharpe {base_sharpe:.2f})."
    )
    return {
        "score": score,
        "neighbor_count": len(neighbors),
        "param_neighbors_profitable_pct": profitable_pct,
        "neighbor_sharpe_median": float(q50),
        "neighbor_sharpe_iqr": iqr,
        "neighbor_sharpe_std": std,
        "neighbors": neighbors,
        "explanation": explanation,
    }


def compute_2d_heatmap(
    df: pd.DataFrame,
    strategy_name: str,
    base_params: dict[str, Any],
    x_param: str,
    x_values: list[Any],
    y_param: str,
    y_values: list[Any],
    cfg: EngineConfig,
    timeframe: str = "1h",
    filters: StrategyFilters | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate 2D parameter grid for visual plateau vs overfit-spike inspection."""
    cells: list[dict[str, Any]] = []
    for yv in y_values:
        for xv in x_values:
            cand = {**base_params, x_param: xv, y_param: yv}
            try:
                strat = create_strategy(strategy_name, params=cand, filters=filters)
                res = run_backtest(df, strat, cfg, timeframe=timeframe)
                m = res.metrics
                cells.append(
                    {
                        "x": xv,
                        "y": yv,
                        "sharpe": float(m["sharpe"]),
                        "total_return": float(m["total_return"]),
                        "max_drawdown": float(m["max_drawdown"]),
                        "trade_count": int(m["trade_count"]),
                        "valid": True,
                    }
                )
            except ValueError:
                cells.append(
                    {
                        "x": xv,
                        "y": yv,
                        "sharpe": None,
                        "total_return": None,
                        "max_drawdown": None,
                        "trade_count": 0,
                        "valid": False,
                    }
                )
    return {
        "x_param": x_param,
        "x_values": x_values,
        "y_param": y_param,
        "y_values": y_values,
        "cells": cells,
    }
