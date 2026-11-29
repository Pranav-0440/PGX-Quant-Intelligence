"""Comprehensive performance, risk, drag, benchmark, and monthly return metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from app.data.binance_client import TF_SECONDS

HOURS_PER_YEAR = 8760.0


def _max_dd_and_duration(equity: np.ndarray, timestamps: pd.DatetimeIndex) -> tuple[float, int, float]:
    if len(equity) == 0:
        return 0.0, 0, 0.0
    peak = np.maximum.accumulate(equity)
    dd = np.where(peak > 0.0, (peak - equity) / peak, 0.0)
    max_dd = float(dd.max())

    max_bars = 0
    max_hours = 0.0
    peak_idx = 0
    for i in range(len(equity)):
        if equity[i] >= peak[i]:
            peak_idx = i
        else:
            bars = i - peak_idx
            if bars > max_bars:
                max_bars = bars
            hrs = (timestamps[i] - timestamps[peak_idx]).total_seconds() / 3600.0
            if hrs > max_hours:
                max_hours = hrs
    return max_dd, int(max_bars), float(max_hours)


def compute_metrics(
    equity_curve: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    candles: pd.DataFrame,
    timeframe: str,
    initial_capital: float,
    liquidation_count: int = 0,
) -> dict[str, Any]:
    """Compute full performance, risk, drag, buy-and-hold benchmark, and monthly table."""
    if timeframe not in TF_SECONDS:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    step_hours = TF_SECONDS[timeframe] / 3600.0
    ppy = HOURS_PER_YEAR / step_hours

    if not equity_curve:
        return {
            "total_return": 0.0,
            "annualized_return": 0.0,
            "cagr": 0.0,
            "volatility": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
            "max_drawdown": 0.0,
            "max_drawdown_duration_bars": 0,
            "max_drawdown_duration_hours": 0.0,
            "profit_factor": 0.0,
            "win_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "expectancy": 0.0,
            "exposure_time": 0.0,
            "turnover": 0.0,
            "trade_count": 0,
            "liquidation_count": liquidation_count,
            "total_fees": 0.0,
            "fee_drag_pct": 0.0,
            "total_funding_paid": 0.0,
            "funding_drag_pct": 0.0,
            "net_pnl": 0.0,
            "final_equity": initial_capital,
            "benchmark_return": 0.0,
            "benchmark_cagr": 0.0,
            "benchmark_sharpe": 0.0,
            "benchmark_max_drawdown": 0.0,
            "excess_return": 0.0,
            "monthly_returns": [],
            "benchmark_equity": [],
        }

    eq_df = pd.DataFrame(equity_curve)
    eq_df["ts"] = pd.to_datetime(eq_df["ts"], utc=True)
    ts_idx = pd.DatetimeIndex(eq_df["ts"])
    eq = eq_df["equity"].to_numpy(dtype=float)

    final_equity = float(eq[-1])
    net_pnl = final_equity - float(initial_capital)
    total_return = (final_equity / float(initial_capital)) - 1.0

    elapsed_hours = max(step_hours, (ts_idx[-1] - ts_idx[0]).total_seconds() / 3600.0 + step_hours)
    years = elapsed_hours / HOURS_PER_YEAR

    if final_equity > 0.0 and years > 0.0:
        cagr = (final_equity / float(initial_capital)) ** (1.0 / years) - 1.0
    else:
        cagr = -1.0

    rets = pd.Series(eq).pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    mean_r = float(rets.mean()) if len(rets) > 0 else 0.0
    std_r = float(rets.std()) if len(rets) > 1 else 0.0
    annualized_return = mean_r * ppy
    volatility = std_r * math.sqrt(ppy)
    sharpe = (mean_r / std_r * math.sqrt(ppy)) if std_r > 0.0 else 0.0

    downside_rms = float(np.sqrt(np.mean(np.minimum(rets.to_numpy(), 0.0) ** 2))) if len(rets) > 0 else 0.0
    sortino = (mean_r / downside_rms * math.sqrt(ppy)) if downside_rms > 0.0 else 0.0

    max_dd, max_dd_bars, max_dd_hours = _max_dd_and_duration(eq, ts_idx)
    calmar = (cagr / max_dd) if max_dd > 0.0 else 0.0

    # Trade statistics
    n_trades = len(trades)
    if n_trades > 0:
        t_df = pd.DataFrame(trades)
        pnls = t_df["pnl"].to_numpy(dtype=float)
        wins = pnls[pnls > 0.0]
        losses = pnls[pnls < 0.0]
        gp = float(wins.sum()) if len(wins) > 0 else 0.0
        gl = float(-losses.sum()) if len(losses) > 0 else 0.0
        profit_factor = (gp / gl) if gl > 0.0 else (float("inf") if gp > 0.0 else 0.0)
        win_rate = float((pnls > 0.0).mean())
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        expectancy = float(pnls.mean())
        total_fees = float(t_df["fees"].sum())
        total_funding_paid = float(t_df["funding_paid"].sum())
        total_notional = float((t_df["qty"] * (t_df["entry_price"] + t_df["exit_price"])).sum())
        avg_eq = max(1e-9, float(eq.mean()))
        turnover = total_notional / avg_eq
        bars_held = int(t_df["holding_bars"].sum())
        exposure_time = min(1.0, bars_held / max(1, len(eq)))
    else:
        profit_factor = 0.0
        win_rate = 0.0
        avg_win = 0.0
        avg_loss = 0.0
        expectancy = 0.0
        total_fees = 0.0
        total_funding_paid = 0.0
        turnover = 0.0
        exposure_time = 0.0

    # Buy-and-hold benchmark on exact candle close series
    closes = candles["close"].to_numpy(dtype=float)
    bh_eq = float(initial_capital) * (closes / float(closes[0]))
    bh_ret = float(bh_eq[-1] / float(initial_capital) - 1.0)
    bh_cagr = (bh_eq[-1] / float(initial_capital)) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    bh_rets = pd.Series(bh_eq).pct_change().dropna()
    bh_std = float(bh_rets.std()) if len(bh_rets) > 1 else 0.0
    bh_sharpe = (float(bh_rets.mean()) / bh_std * math.sqrt(ppy)) if bh_std > 0 else 0.0
    bh_mdd, _, _ = _max_dd_and_duration(bh_eq, ts_idx)

    # Monthly returns table
    eq_series = pd.Series(eq, index=ts_idx)
    monthly_ends = eq_series.resample("ME").last().dropna()
    monthly_rows: list[dict[str, Any]] = []
    prev_val = float(initial_capital)
    for m_ts, m_val in monthly_ends.items():
        m_ret = (float(m_val) / prev_val - 1.0) if prev_val > 0 else 0.0
        monthly_rows.append(
            {
                "year": int(m_ts.year),
                "month": int(m_ts.month),
                "label": f"{m_ts.year:04d}-{m_ts.month:02d}",
                "return_pct": float(m_ret),
            }
        )
        prev_val = float(m_val)

    return {
        "total_return": float(total_return),
        "annualized_return": float(annualized_return),
        "cagr": float(cagr),
        "volatility": float(volatility),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "calmar": float(calmar),
        "max_drawdown": float(max_dd),
        "max_drawdown_duration_bars": max_dd_bars,
        "max_drawdown_duration_hours": max_dd_hours,
        "profit_factor": float(profit_factor) if math.isfinite(profit_factor) else None,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "exposure_time": float(exposure_time),
        "turnover": float(turnover),
        "trade_count": n_trades,
        "liquidation_count": int(liquidation_count),
        "total_fees": total_fees,
        "fee_drag_pct": total_fees / float(initial_capital),
        "total_funding_paid": total_funding_paid,
        "funding_drag_pct": total_funding_paid / float(initial_capital),
        "net_pnl": float(net_pnl),
        "final_equity": float(final_equity),
        "benchmark_return": bh_ret,
        "benchmark_cagr": float(bh_cagr),
        "benchmark_sharpe": float(bh_sharpe),
        "benchmark_max_drawdown": float(bh_mdd),
        "excess_return": float(total_return - bh_ret),
        "monthly_returns": monthly_rows,
        "benchmark_equity": [
            {"ts": ts.isoformat(), "equity": float(val)}
            for ts, val in zip(ts_idx, bh_eq)
        ],
    }
