"""Purged chronological train/test splits and rolling walk-forward validation."""

from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from app.engine.metrics import compute_metrics
from app.engine.portfolio import EngineConfig
from app.engine.runner import run_backtest
from app.strategies.base import StrategyFilters
from app.strategies.builtins import create_strategy


def purged_train_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    purge_bars: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split DataFrame chronologically with an explicit purge gap to avoid boundary leakage."""
    if not (0.2 <= train_ratio <= 0.9):
        raise ValueError("train_ratio must be in [0.2, 0.9]")
    n = len(df)
    split_idx = int(n * train_ratio)
    oos_start = min(n - 1, split_idx + max(0, purge_bars))
    df_is = df.iloc[:split_idx].reset_index(drop=True)
    df_oos = df.iloc[oos_start:].reset_index(drop=True)
    return df_is, df_oos


def evaluate_is_oos_decay(
    df: pd.DataFrame,
    strategy_name: str,
    params: dict[str, Any],
    cfg: EngineConfig,
    timeframe: str = "1h",
    train_ratio: float = 0.70,
    purge_bars: int = 24,
    filters: StrategyFilters | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate fixed parameters on purged in-sample vs out-of-sample split."""
    df_is, df_oos = purged_train_test_split(df, train_ratio=train_ratio, purge_bars=purge_bars)

    strat_is = create_strategy(strategy_name, params=params, filters=filters)
    strat_oos = create_strategy(strategy_name, params=params, filters=filters)

    res_is = run_backtest(df_is, strat_is, cfg, timeframe=timeframe)
    res_oos = run_backtest(df_oos, strat_oos, cfg, timeframe=timeframe)

    is_sh = float(res_is.metrics["sharpe"])
    oos_sh = float(res_oos.metrics["sharpe"])
    is_ret = float(res_is.metrics["total_return"])
    oos_ret = float(res_oos.metrics["total_return"])

    # Efficiency ratio measures fraction of IS risk-adjusted edge retained OOS.
    if is_sh > 1e-6:
        efficiency = oos_sh / is_sh
    elif oos_sh > 0.0:
        efficiency = 1.0
    else:
        efficiency = 0.0

    # Score (0-100): rewards positive OOS Sharpe and low IS->OOS decay, penalizes collapse.
    if oos_sh <= 0.0:
        # Still award small partial points if barely negative vs catastrophic collapse
        oos_score = max(0.0, 20.0 + 15.0 * oos_sh)
    else:
        base_edge = min(50.0, oos_sh * 30.0)
        retention = min(50.0, max(0.0, efficiency) * 50.0)
        oos_score = base_edge + retention
    if int(res_oos.metrics["trade_count"]) < 15:
        oos_score *= 0.6  # thin OOS sample penalty

    score = float(np.clip(oos_score, 0.0, 100.0))
    explanation = (
        f"IS Sharpe {is_sh:.2f} ({res_is.metrics['trade_count']} trades) vs "
        f"OOS Sharpe {oos_sh:.2f} ({res_oos.metrics['trade_count']} trades), "
        f"efficiency ratio {efficiency:.2f}."
    )

    return {
        "score": score,
        "train_bars": len(df_is),
        "test_bars": len(df_oos),
        "purge_bars": purge_bars,
        "is_sharpe": is_sh,
        "oos_sharpe": oos_sh,
        "is_return": is_ret,
        "oos_return": oos_ret,
        "is_max_dd": -float(res_is.metrics["max_drawdown"]),
        "oos_max_dd": -float(res_oos.metrics["max_drawdown"]),
        "is_trades": int(res_is.metrics["trade_count"]),
        "oos_trades": int(res_oos.metrics["trade_count"]),
        "efficiency_ratio": float(efficiency),
        "is_result": res_is,
        "oos_result": res_oos,
        "explanation": explanation,
    }


def _valid_param_grid(
    strategy_name: str,
    param_grid: dict[str, list[Any]],
    filters: StrategyFilters | dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not param_grid:
        return [{}]
    keys = list(param_grid.keys())
    vals = [v if isinstance(v, list) else [v] for v in param_grid.values()]
    valid: list[dict[str, Any]] = []
    for combo in itertools.product(*vals):
        cand = dict(zip(keys, combo))
        try:
            create_strategy(strategy_name, params=cand, filters=filters)
            valid.append(cand)
        except ValueError:
            continue
    return valid


def rolling_walk_forward(
    df: pd.DataFrame,
    strategy_name: str,
    param_grid: dict[str, list[Any]],
    cfg: EngineConfig,
    timeframe: str = "1h",
    train_bars: int = 3500,
    test_bars: int = 1200,
    purge_bars: int = 24,
    min_trades: int = 15,
    dd_cap: float = 0.30,
    filters: StrategyFilters | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rolling purged walk-forward optimization returning stitched OOS curve and decay metrics."""
    candidates = _valid_param_grid(strategy_name, param_grid, filters=filters)
    if not candidates:
        raise ValueError("No valid parameter combinations in param_grid")

    n = len(df)
    splits: list[tuple[slice, slice]] = []
    i = 0
    while i + train_bars + purge_bars + test_bars <= n:
        splits.append((slice(i, i + train_bars), slice(i + train_bars + purge_bars, i + train_bars + purge_bars + test_bars)))
        i += test_bars

    if not splits:
        raise ValueError(
            f"Dataset length {n} insufficient for train={train_bars}, purge={purge_bars}, test={test_bars}"
        )

    folds: list[dict[str, Any]] = []
    stitched_eq: list[dict[str, Any]] = []
    oos_trades_all: list[dict[str, Any]] = []
    cur_capital = float(cfg.initial_capital)
    prev_best: dict[str, Any] | None = None
    param_changes = 0

    for fold_idx, (tr_sl, te_sl) in enumerate(splits):
        df_tr = df.iloc[tr_sl].reset_index(drop=True)
        df_te = df.iloc[te_sl].reset_index(drop=True)

        best_cand = candidates[0]
        best_obj = -1e12
        best_tr_metrics: dict[str, Any] | None = None

        for cand in candidates:
            strat = create_strategy(strategy_name, params=cand, filters=filters)
            res = run_backtest(df_tr, strat, cfg, timeframe=timeframe)
            m = res.metrics
            if int(m["trade_count"]) < min_trades:
                obj = -1e9 + float(m["trade_count"])
            else:
                obj = float(m["sharpe"]) - 5.0 * max(0.0, float(m["max_drawdown"]) - dd_cap)
            if obj > best_obj:
                best_obj = obj
                best_cand = cand
                best_tr_metrics = m

        if prev_best is not None and best_cand != prev_best:
            param_changes += 1
        prev_best = best_cand

        strat_te = create_strategy(strategy_name, params=best_cand, filters=filters)
        # Scale test capital cleanly so stitched curve compounds across folds
        fold_cfg = replace(cfg, initial_capital=cur_capital)
        res_te = run_backtest(df_te, strat_te, fold_cfg, timeframe=timeframe)
        if res_te.equity_curve:
            stitched_eq.extend(res_te.equity_curve)
            cur_capital = float(res_te.equity_curve[-1]["equity"])
        if res_te.trades:
            oos_trades_all.extend(res_te.trades)

        assert best_tr_metrics is not None
        folds.append(
            {
                "fold": fold_idx + 1,
                "train_start": pd.Timestamp(df_tr["ts"].iloc[0]).isoformat(),
                "train_end": pd.Timestamp(df_tr["ts"].iloc[-1]).isoformat(),
                "test_start": pd.Timestamp(df_te["ts"].iloc[0]).isoformat(),
                "test_end": pd.Timestamp(df_te["ts"].iloc[-1]).isoformat(),
                "params": best_cand,
                "is_sharpe": float(best_tr_metrics["sharpe"]),
                "oos_sharpe": float(res_te.metrics["sharpe"]),
                "oos_return": float(res_te.metrics["total_return"]),
                "oos_max_dd": -float(res_te.metrics["max_drawdown"]),
                "oos_trades": int(res_te.metrics["trade_count"]),
            }
        )

    stitched_metrics = compute_metrics(
        equity_curve=stitched_eq,
        trades=oos_trades_all,
        candles=df.iloc[splits[0][1].start : splits[-1][1].stop].reset_index(drop=True),
        timeframe=timeframe,
        initial_capital=cfg.initial_capital,
        liquidation_count=sum(1 for t in oos_trades_all if t.get("liquidated")),
    )

    is_sharpe_mean = float(np.mean([f["is_sharpe"] for f in folds]))
    oos_sharpe = float(stitched_metrics["sharpe"])
    efficiency = (oos_sharpe / is_sharpe_mean) if is_sharpe_mean > 1e-6 else 0.0
    folds_positive = float(np.mean([1.0 if f["oos_return"] > 0.0 else 0.0 for f in folds]))
    param_stability = 1.0 - (param_changes / max(1, len(folds) - 1)) if len(folds) > 1 else 1.0

    return {
        "folds": folds,
        "combos_tried": len(candidates),
        "is_sharpe_mean": is_sharpe_mean,
        "oos_sharpe": oos_sharpe,
        "oos_return": float(stitched_metrics["total_return"]),
        "oos_max_dd": -float(stitched_metrics["max_drawdown"]),
        "oos_trades": int(stitched_metrics["trade_count"]),
        "efficiency_ratio": float(efficiency),
        "folds_positive_pct": folds_positive,
        "param_stability": float(param_stability),
        "stitched_equity": stitched_eq,
    }
