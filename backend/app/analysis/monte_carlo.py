"""Block-bootstrap Monte Carlo simulation on realized trades for return, drawdown, and ruin CI."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

DISCLAIMER = "Resampled scenarios from historical trades, not predictions."


def _histogram(vals: np.ndarray, bins: int = 12) -> list[dict[str, float | int]]:
    if len(vals) == 0:
        return []
    counts, edges = np.histogram(vals, bins=bins)
    return [
        {"bin_start": float(edges[i]), "bin_end": float(edges[i + 1]), "count": int(counts[i])}
        for i in range(len(counts))
    ]


def run_monte_carlo(
    trades: list[dict[str, Any]],
    initial_capital: float = 10_000.0,
    n_sims: int = 1500,
    block_size: int = 5,
    ruin_drawdown_threshold: float = 0.50,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap historical trades 1,000+ times using circular blocks to preserve streak clustering.

    Non-obvious design choice: Trade returns are scaled as net_pnl / initial_capital
    (or compounded incrementally using equity_at_entry when available) and resampled
    in circular blocks (`block_size=5`) rather than i.i.d. single-trade shuffles so
    volatility clustering and regime losing streaks remain intact.
    """
    if n_sims < 1000:
        raise ValueError("n_sims must be >= 1000 for reliable Monte Carlo confidence intervals")

    if not trades:
        return {
            "score": 0.0,
            "n_sims": n_sims,
            "block_size": block_size,
            "n_trades": 0,
            "return_p5": 0.0,
            "return_p50": 0.0,
            "return_p95": 0.0,
            "dd_p50": 0.0,
            "dd_p95": 0.0,
            "prob_ruin": 1.0,
            "ruin_threshold": ruin_drawdown_threshold,
            "return_histogram": [],
            "dd_histogram": [],
            "disclaimer": DISCLAIMER,
            "explanation": "Zero historical trades available for Monte Carlo resampling.",
        }

    # Reconstruct sequential per-trade fractional equity returns from realized PnL path
    trade_rets = np.empty(len(trades), dtype=float)
    eq = float(initial_capital)
    for idx, t in enumerate(trades):
        pnl = float(t["pnl"])
        r = pnl / eq if eq > 1e-6 else -1.0
        trade_rets[idx] = max(-0.999, r)
        eq = max(1e-6, eq + pnl)

    n = len(trade_rets)
    eff_block = max(1, min(int(block_size), n))
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / eff_block))
    starts = rng.integers(0, n, size=(n_sims, n_blocks))
    offsets = np.arange(eff_block)
    idx_mat = ((starts[:, :, None] + offsets[None, None, :]) % n).reshape(n_sims, -1)[:, :n]

    sampled = trade_rets[idx_mat]
    paths = np.cumprod(1.0 + sampled, axis=1)
    final_rets = paths[:, -1] - 1.0
    peaks = np.maximum(1.0, np.maximum.accumulate(paths, axis=1))
    drawdowns = (peaks - paths) / peaks
    max_dds = drawdowns.max(axis=1)

    r_p5, r_p50, r_p95 = np.percentile(final_rets, [5.0, 50.0, 95.0])
    dd_p50, dd_p95 = np.percentile(max_dds, [50.0, 95.0])
    prob_ruin = float(np.mean((max_dds >= ruin_drawdown_threshold) | (paths.min(axis=1) <= 1.0 - ruin_drawdown_threshold)))

    # Score (0-100): rewards positive 5th-percentile return, low 95th-percentile DD, and low ruin prob
    p5_pts = float(np.clip((r_p5 + 0.20) / 0.40, 0.0, 1.0)) * 35.0
    p50_pts = float(np.clip(r_p50 / 0.30, 0.0, 1.0)) * 25.0
    dd_pts = float(np.clip(1.0 - dd_p95 / 0.60, 0.0, 1.0)) * 20.0
    ruin_pts = float(np.clip(1.0 - prob_ruin * 4.0, 0.0, 1.0)) * 20.0
    score = float(np.clip(p5_pts + p50_pts + dd_pts + ruin_pts, 0.0, 100.0))

    explanation = (
        f"Across {n_sims} block-bootstrap simulations (block={eff_block}), median return is "
        f"{r_p50 * 100:.1f}% (5th pct {r_p5 * 100:.1f}%), 95th-pct max drawdown is "
        f"{-dd_p95 * 100:.1f}%, and probability of >={ruin_drawdown_threshold * 100:.0f}% ruin is {prob_ruin * 100:.1f}%."
    )

    return {
        "score": score,
        "n_sims": int(n_sims),
        "block_size": int(eff_block),
        "n_trades": int(n),
        "return_p5": float(r_p5),
        "return_p50": float(r_p50),
        "return_p95": float(r_p95),
        "dd_p50": -float(dd_p50),
        "dd_p95": -float(dd_p95),
        "prob_ruin": prob_ruin,
        "ruin_threshold": ruin_drawdown_threshold,
        "return_histogram": _histogram(final_rets),
        "dd_histogram": _histogram(-max_dds),
        "disclaimer": DISCLAIMER,
        "explanation": explanation,
    }
