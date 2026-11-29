"""Causal technical indicator helpers for O(1)-tail strategy evaluation."""

from __future__ import annotations

import numpy as np


def sma_series(arr: np.ndarray, n: int) -> np.ndarray:
    """Compute causal Simple Moving Average over a 1D numpy array."""
    if n < 1 or len(arr) < n:
        return np.full(len(arr), np.nan, dtype=float)
    csum = np.cumsum(arr, dtype=float)
    out = np.full(len(arr), np.nan, dtype=float)
    out[n - 1 :] = (csum[n - 1 :] - np.concatenate(([0.0], csum[: len(arr) - n]))) / float(n)
    return out


def ema_series(arr: np.ndarray, n: int) -> np.ndarray:
    """Compute causal Exponential Moving Average over a 1D numpy array."""
    if len(arr) == 0:
        return np.empty(0, dtype=float)
    alpha = 2.0 / (float(n) + 1.0)
    out = np.empty(len(arr), dtype=float)
    out[0] = float(arr[0])
    for i in range(1, len(arr)):
        out[i] = alpha * float(arr[i]) + (1.0 - alpha) * out[i - 1]
    return out


def rsi_series(closes: np.ndarray, n: int = 14) -> np.ndarray:
    """Compute Wilder-smoothed RSI strictly causally."""
    m = len(closes)
    out = np.full(m, np.nan, dtype=float)
    if m <= n:
        return out
    deltas = np.diff(closes)
    gains = np.where(deltas > 0.0, deltas, 0.0)
    losses = np.where(deltas < 0.0, -deltas, 0.0)

    alpha = 1.0 / float(n)
    avg_up = float(gains[:n].mean())
    avg_dn = float(losses[:n].mean())
    for i in range(n, m - 1):
        avg_up = alpha * float(gains[i]) + (1.0 - alpha) * avg_up
        avg_dn = alpha * float(losses[i]) + (1.0 - alpha) * avg_dn
        if avg_dn == 0.0:
            out[i + 1] = 100.0 if avg_up > 0.0 else 50.0
        else:
            rs = avg_up / avg_dn
            out[i + 1] = 100.0 - 100.0 / (1.0 + rs)
    # Fill exact bar n with initial Wilder average
    if losses[:n].mean() == 0.0:
        out[n] = 100.0 if gains[:n].mean() > 0.0 else 50.0
    else:
        rs0 = float(gains[:n].mean()) / float(losses[:n].mean())
        out[n] = 100.0 - 100.0 / (1.0 + rs0)
    return out


def atr_series(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, n: int = 14) -> np.ndarray:
    """Compute Wilder-smoothed Average True Range."""
    m = len(closes)
    out = np.full(m, np.nan, dtype=float)
    if m == 0:
        return out
    tr = np.empty(m, dtype=float)
    tr[0] = float(highs[0] - lows[0])
    for i in range(1, m):
        tr[i] = max(
            float(highs[i] - lows[i]),
            abs(float(highs[i] - closes[i - 1])),
            abs(float(lows[i] - closes[i - 1])),
        )
    if m < n:
        return out
    alpha = 1.0 / float(n)
    val = float(tr[:n].mean())
    out[n - 1] = val
    for i in range(n, m):
        val = alpha * float(tr[i]) + (1.0 - alpha) * val
        out[i] = val
    return out


def adx_last(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, n: int = 14) -> float:
    """Compute latest Wilder ADX value over provided history slice."""
    m = len(closes)
    if m < 2 * n:
        return 0.0
    alpha = 1.0 / float(n)
    atr_v = float(highs[0] - lows[0])
    p_dm = 0.0
    m_dm = 0.0
    adx_v = 0.0
    dx_started = False
    for i in range(1, m):
        tr = max(
            float(highs[i] - lows[i]),
            abs(float(highs[i] - closes[i - 1])),
            abs(float(lows[i] - closes[i - 1])),
        )
        up = float(highs[i] - highs[i - 1])
        dn = float(lows[i - 1] - lows[i])
        plus = up if (up > dn and up > 0.0) else 0.0
        minus = dn if (dn > up and dn > 0.0) else 0.0
        atr_v = alpha * tr + (1.0 - alpha) * atr_v
        p_dm = alpha * plus + (1.0 - alpha) * p_dm
        m_dm = alpha * minus + (1.0 - alpha) * m_dm
        if i >= n and atr_v > 0.0:
            pdi = 100.0 * p_dm / atr_v
            mdi = 100.0 * m_dm / atr_v
            denom = pdi + mdi
            dx = 100.0 * abs(pdi - mdi) / denom if denom > 0.0 else 0.0
            if not dx_started:
                adx_v = dx
                dx_started = True
            else:
                adx_v = alpha * dx + (1.0 - alpha) * adx_v
    return float(adx_v)
