"""Incremental causal ATR and market regime tagger (trend x volatility)."""

from __future__ import annotations

from collections import deque

import numpy as np


class CausalRegimeTracker:
    """Tracks causal Wilder ATR(14), ADX(14), EMA(200), and rolling ATR% percentile rank.

    Updated bar-by-bar at candle close t so only closed bars [0..t] inform entry regime tags
    and trailing volatility slippage.
    """

    def __init__(self, atr_period: int = 14, ema_period: int = 200, vol_window: int = 500) -> None:
        self.atr_period = atr_period
        self.ema_period = ema_period
        self.vol_window = vol_window

        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._count: int = 0

        self._atr: float = 0.0
        self._plus_dm_ema: float = 0.0
        self._minus_dm_ema: float = 0.0
        self._adx: float = 0.0
        self._dx_count: int = 0
        self._ema_trend: float = 0.0
        self._atr_pct_hist: deque[float] = deque(maxlen=vol_window)

        self.current_atr: float = 0.0
        self.current_adx: float = 0.0
        self.current_regime: str = "range_mid_vol"

    def update(self, high: float, low: float, close: float) -> tuple[float, str]:
        """Advance causal state with newly closed bar (high, low, close)."""
        self._count += 1
        alpha_w = 1.0 / self.atr_period
        alpha_e = 2.0 / (self.ema_period + 1.0)

        if self._prev_close is None:
            tr = high - low
            self._atr = tr
            self._ema_trend = close
            plus_dm = 0.0
            minus_dm = 0.0
        else:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            self._atr = alpha_w * tr + (1.0 - alpha_w) * self._atr
            self._ema_trend = alpha_e * close + (1.0 - alpha_e) * self._ema_trend

            up_move = high - self._prev_high  # type: ignore[operator]
            dn_move = self._prev_low - low    # type: ignore[operator]
            plus_dm = up_move if (up_move > dn_move and up_move > 0.0) else 0.0
            minus_dm = dn_move if (dn_move > up_move and dn_move > 0.0) else 0.0

        self._plus_dm_ema = alpha_w * plus_dm + (1.0 - alpha_w) * self._plus_dm_ema
        self._minus_dm_ema = alpha_w * minus_dm + (1.0 - alpha_w) * self._minus_dm_ema

        if self._atr > 0.0 and self._count >= self.atr_period:
            pdi = 100.0 * self._plus_dm_ema / self._atr
            mdi = 100.0 * self._minus_dm_ema / self._atr
            denom = pdi + mdi
            dx = 100.0 * abs(pdi - mdi) / denom if denom > 0.0 else 0.0
            if self._dx_count == 0:
                self._adx = dx
            else:
                self._adx = alpha_w * dx + (1.0 - alpha_w) * self._adx
            self._dx_count += 1

        atr_pct = (self._atr / close) if close > 0.0 else 0.0
        self._atr_pct_hist.append(atr_pct)

        if len(self._atr_pct_hist) >= 30:
            arr = np.fromiter(self._atr_pct_hist, dtype=float)
            rank = float((arr <= atr_pct).mean())
            vol_label = "high_vol" if rank >= 0.70 else ("low_vol" if rank <= 0.30 else "mid_vol")
        else:
            vol_label = "mid_vol"

        trend_label = "trend" if (self._count >= 28 and self._adx > 25.0) else "range"
        self.current_atr = self._atr if self._count >= 2 else 0.0
        self.current_adx = self._adx
        self.current_regime = f"{trend_label}_{vol_label}"

        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        return self.current_atr, self.current_regime
