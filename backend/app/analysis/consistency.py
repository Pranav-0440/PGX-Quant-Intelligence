"""Cross-period, cross-asset, regime attribution, and 2x transaction cost stress checks."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from app.data.loader import MarketDataLoader
from app.engine.portfolio import EngineConfig
from app.engine.runner import run_backtest
from app.strategies.base import StrategyFilters
from app.strategies.builtins import create_strategy


def analyze_cross_consistency(
    df: pd.DataFrame,
    strategy_name: str,
    params: dict[str, Any],
    cfg: EngineConfig,
    primary_symbol: str = "BTCUSDT",
    peer_symbols: tuple[str, ...] = ("ETHUSDT",),
    timeframe: str = "1h",
    n_periods: int = 3,
    loader: MarketDataLoader | None = None,
    filters: StrategyFilters | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Test whether strategy performance holds across chronological sub-periods and peer assets."""
    n = len(df)
    chunk = max(1, n // n_periods)
    period_results: list[dict[str, Any]] = []
    for p_idx in range(n_periods):
        s_i = p_idx * chunk
        e_i = n if p_idx == n_periods - 1 else (p_idx + 1) * chunk
        sub = df.iloc[s_i:e_i].reset_index(drop=True)
        if len(sub) < 60:
            continue
        strat = create_strategy(strategy_name, params=params, filters=filters)
        res = run_backtest(sub, strat, cfg, timeframe=timeframe)
        period_results.append(
            {
                "period": p_idx + 1,
                "start": pd.Timestamp(sub["ts"].iloc[0]).strftime("%Y-%m-%d"),
                "end": pd.Timestamp(sub["ts"].iloc[-1]).strftime("%Y-%m-%d"),
                "sharpe": float(res.metrics["sharpe"]),
                "total_return": float(res.metrics["total_return"]),
                "trade_count": int(res.metrics["trade_count"]),
            }
        )

    period_profitable_pct = (
        float(np.mean([1.0 if p["total_return"] > 0.0 else 0.0 for p in period_results]))
        if period_results
        else 0.0
    )

    # Cross-asset evaluation on peer assets covering overlapping date window
    data_loader = loader or MarketDataLoader()
    start_ts = df["ts"].iloc[0]
    end_ts = df["ts"].iloc[-1]
    asset_results: list[dict[str, Any]] = []
    for sym in peer_symbols:
        if sym.upper() == primary_symbol.upper():
            continue
        try:
            peer = data_loader.load_dataset(sym, timeframe, start=start_ts, end=end_ts)
            if len(peer.merged) < 100:
                continue
            strat = create_strategy(strategy_name, params=params, filters=filters)
            res = run_backtest(peer.merged, strat, cfg, timeframe=timeframe)
            asset_results.append(
                {
                    "symbol": sym.upper(),
                    "sharpe": float(res.metrics["sharpe"]),
                    "total_return": float(res.metrics["total_return"]),
                    "max_drawdown": float(res.metrics["max_drawdown"]),
                    "trade_count": int(res.metrics["trade_count"]),
                }
            )
        except FileNotFoundError:
            continue

    peer_profitable_pct = (
        float(np.mean([1.0 if a["total_return"] > 0.0 else 0.0 for a in asset_results]))
        if asset_results
        else period_profitable_pct
    )

    score = float(np.clip(100.0 * (0.55 * period_profitable_pct + 0.45 * peer_profitable_pct), 0.0, 100.0))
    explanation = (
        f"Profitable in {sum(1 for p in period_results if p['total_return'] > 0)}/{len(period_results)} "
        f"sub-periods and {sum(1 for a in asset_results if a['total_return'] > 0)}/{len(asset_results)} peer assets."
    )
    return {
        "score": score,
        "period_profitable_pct": period_profitable_pct,
        "peer_profitable_pct": peer_profitable_pct,
        "periods": period_results,
        "peer_assets": asset_results,
        "explanation": explanation,
    }


def analyze_regimes_and_cost_stress(
    df: pd.DataFrame,
    trades: list[dict[str, Any]],
    strategy_name: str,
    params: dict[str, Any],
    cfg: EngineConfig,
    timeframe: str = "1h",
    filters: StrategyFilters | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute PnL attribution by causal market regime and 2x transaction cost stress test."""
    regimes: dict[str, dict[str, Any]] = {}
    total_abs_pnl = sum(abs(float(t["pnl"])) for t in trades) or 1.0
    total_net_pnl = sum(float(t["pnl"]) for t in trades)
    denom = abs(total_net_pnl) if abs(total_net_pnl) > 1e-6 else total_abs_pnl

    by_reg: dict[str, list[dict[str, Any]]] = {}
    for t in trades:
        reg = str(t.get("regime_at_entry") or "unknown")
        by_reg.setdefault(reg, []).append(t)

    for reg_name, group in sorted(by_reg.items()):
        net_p = float(sum(float(x["pnl"]) for x in group))
        wins = float(sum(1 for x in group if float(x["pnl"]) > 0.0))
        regimes[reg_name] = {
            "trade_count": len(group),
            "win_rate": wins / len(group),
            "net_pnl": net_p,
            "pnl_share": net_p / denom,
            "expectancy": net_p / len(group),
        }

    # Stress test at 2x fees and 2x slippage to reveal fee-sensitive fragile strategies
    stress_cfg = replace(
        cfg,
        maker_fee_bps=cfg.maker_fee_bps * 2.0,
        taker_fee_bps=cfg.taker_fee_bps * 2.0,
        base_slippage_bps=cfg.base_slippage_bps * 2.0,
        vol_slippage_mult=cfg.vol_slippage_mult * 2.0,
    )
    strat_2x = create_strategy(strategy_name, params=params, filters=filters)
    res_2x = run_backtest(df, strat_2x, stress_cfg, timeframe=timeframe)
    sharpe_2x = float(res_2x.metrics["sharpe"])
    return_2x = float(res_2x.metrics["total_return"])
    survives_2x = sharpe_2x > 0.0 and return_2x > 0.0

    # Regime diversity: penalize strategies whose profits rely overwhelmingly (>85%) on 1 regime
    pos_shares = [max(0.0, v["pnl_share"]) for v in regimes.values()]
    max_concentration = max(pos_shares) if pos_shares else 1.0
    diversity_pts = float(np.clip(1.0 - max(0.0, max_concentration - 0.5) / 0.5, 0.0, 1.0)) * 50.0
    cost_pts = 50.0 if survives_2x else max(0.0, 25.0 + 12.5 * sharpe_2x)
    score = float(np.clip(diversity_pts + cost_pts, 0.0, 100.0))

    explanation = (
        f"2x cost stress Sharpe {sharpe_2x:.2f} (return {return_2x * 100:.1f}%); "
        f"peak single-regime PnL share {max_concentration:.2f}."
    )
    return {
        "score": score,
        "regimes": regimes,
        "cost_stress_2x": {
            "sharpe": sharpe_2x,
            "total_return": return_2x,
            "max_drawdown": float(res_2x.metrics["max_drawdown"]),
            "survives_2x": survives_2x,
        },
        "max_regime_concentration": float(max_concentration),
        "explanation": explanation,
    }
