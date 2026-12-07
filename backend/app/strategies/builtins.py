"""Four built-in causal perpetuals strategies + factory registry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from app.strategies.base import Strategy, StrategyFilters, StrategyParamSpec
from app.strategies.indicators import ema_series, rsi_series, sma_series

if TYPE_CHECKING:
    from app.engine.data_feed import CausalHistoryView


class SmaEmaCrossoverStrategy(Strategy):
    """SMA/EMA trend crossover supporting long-only or long/short execution."""

    name = "ma_crossover"
    description = "Fast/slow moving average crossover (SMA or EMA) with optional shorting."

    def __init__(self, params: dict[str, Any] | None = None, filters: StrategyFilters | None = None) -> None:
        super().__init__(params=params, filters=filters)
        self._last_target: Literal[-1, 0, 1] = 0
        self._bars_seen: int = 0
        self._ema_fast: float = 0.0
        self._ema_slow: float = 0.0

    def reset(self) -> None:
        self._last_target = 0
        self._bars_seen = 0
        self._ema_fast = 0.0
        self._ema_slow = 0.0

    @classmethod
    def param_schema(cls) -> dict[str, StrategyParamSpec]:
        return {
            "ma_type": StrategyParamSpec(type="enum", default="sma", choices=["sma", "ema"], description="Moving average type"),
            "fast": StrategyParamSpec(type="int", default=12, min=2, max=100, description="Fast MA window"),
            "slow": StrategyParamSpec(type="int", default=48, min=5, max=300, description="Slow MA window"),
            "allow_short": StrategyParamSpec(type="bool", default=False, description="Flip short on bearish cross"),
        }

    def validate_params(self) -> None:
        if int(self.params["fast"]) >= int(self.params["slow"]):
            raise ValueError("ma_crossover requires fast < slow")

    def on_bar(self, view: CausalHistoryView) -> Literal[-1, 0, 1]:
        fast_n = int(self.params["fast"])
        slow_n = int(self.params["slow"])
        ma_type = str(self.params["ma_type"])
        allow_short = bool(self.params["allow_short"])

        if ma_type == "sma":
            closes = view.tail("close", slow_n + 2)
            if len(closes) < slow_n + 1:
                return 0
            f_cur = float(closes[-fast_n:].mean())
            f_prev = float(closes[-(fast_n + 1) : -1].mean())
            s_cur = float(closes[-slow_n:].mean())
            s_prev = float(closes[-(slow_n + 1) : -1].mean())
        else:
            # O(1) strictly causal incremental EMA using only current bar close
            c = view.current.close
            self._bars_seen += 1
            if self._bars_seen == 1:
                self._ema_fast = c
                self._ema_slow = c
                return 0
            f_prev = self._ema_fast
            s_prev = self._ema_slow
            af = 2.0 / (fast_n + 1.0)
            as_ = 2.0 / (slow_n + 1.0)
            self._ema_fast = af * c + (1.0 - af) * f_prev
            self._ema_slow = as_ * c + (1.0 - as_) * s_prev
            if self._bars_seen < slow_n + 1:
                return 0
            f_cur = self._ema_fast
            s_cur = self._ema_slow

        cross_up = f_cur > s_cur and f_prev <= s_prev
        cross_dn = f_cur < s_cur and f_prev >= s_prev

        if cross_up:
            if self.apply_entry_filters(view, 1):
                self._last_target = 1
            else:
                self._last_target = 0
        elif cross_dn:
            if allow_short and self.apply_entry_filters(view, -1):
                self._last_target = -1
            else:
                self._last_target = 0

        return self._last_target


class RsiMeanReversionStrategy(Strategy):
    """Wilder RSI mean-reversion strategy entering extremes and exiting on reversion."""

    name = "rsi_mean_reversion"
    description = "Buys oversold RSI recoveries and optionally shorts overbought RSI rollovers."

    def __init__(self, params: dict[str, Any] | None = None, filters: StrategyFilters | None = None) -> None:
        super().__init__(params=params, filters=filters)
        self._last_target: Literal[-1, 0, 1] = 0
        self._bars_seen: int = 0
        self._prev_close: float = 0.0
        self._avg_up: float = 0.0
        self._avg_dn: float = 0.0
        self._init_up_sum: float = 0.0
        self._init_dn_sum: float = 0.0
        self._prev_rsi: float | None = None

    def reset(self) -> None:
        self._last_target = 0
        self._bars_seen = 0
        self._prev_close = 0.0
        self._avg_up = 0.0
        self._avg_dn = 0.0
        self._init_up_sum = 0.0
        self._init_dn_sum = 0.0
        self._prev_rsi = None

    @classmethod
    def param_schema(cls) -> dict[str, StrategyParamSpec]:
        return {
            "rsi_period": StrategyParamSpec(type="int", default=14, min=3, max=50),
            "oversold": StrategyParamSpec(type="float", default=30.0, min=5.0, max=45.0),
            "overbought": StrategyParamSpec(type="float", default=70.0, min=55.0, max=95.0),
            "exit_midline": StrategyParamSpec(type="float", default=50.0, min=40.0, max=65.0),
            "allow_short": StrategyParamSpec(type="bool", default=True),
        }

    def validate_params(self) -> None:
        if float(self.params["oversold"]) >= float(self.params["overbought"]):
            raise ValueError("rsi_mean_reversion requires oversold < overbought")

    def on_bar(self, view: CausalHistoryView) -> Literal[-1, 0, 1]:
        period = int(self.params["rsi_period"])
        oversold = float(self.params["oversold"])
        overbought = float(self.params["overbought"])
        mid = float(self.params["exit_midline"])
        allow_short = bool(self.params["allow_short"])

        c = view.current.close
        self._bars_seen += 1
        if self._bars_seen == 1:
            self._prev_close = c
            return 0

        delta = c - self._prev_close
        self._prev_close = c
        up = delta if delta > 0.0 else 0.0
        dn = -delta if delta < 0.0 else 0.0

        if self._bars_seen <= period + 1:
            self._init_up_sum += up
            self._init_dn_sum += dn
            if self._bars_seen < period + 1:
                return 0
            self._avg_up = self._init_up_sum / float(period)
            self._avg_dn = self._init_dn_sum / float(period)
        else:
            alpha = 1.0 / float(period)
            self._avg_up = alpha * up + (1.0 - alpha) * self._avg_up
            self._avg_dn = alpha * dn + (1.0 - alpha) * self._avg_dn

        if self._avg_dn == 0.0:
            r_cur = 100.0 if self._avg_up > 0.0 else 50.0
        else:
            rs = self._avg_up / self._avg_dn
            r_cur = 100.0 - 100.0 / (1.0 + rs)

        r_prev = self._prev_rsi
        self._prev_rsi = r_cur
        if r_prev is None:
            return 0

        if self._last_target == 1:
            if r_cur >= overbought or (r_cur >= mid and r_prev < mid):
                self._last_target = 0
        elif self._last_target == -1:
            if r_cur <= oversold or (r_cur <= mid and r_prev > mid):
                self._last_target = 0

        if self._last_target == 0:
            if r_cur > oversold and r_prev <= oversold and self.apply_entry_filters(view, 1):
                self._last_target = 1
            elif allow_short and r_cur < overbought and r_prev >= overbought and self.apply_entry_filters(view, -1):
                self._last_target = -1

        return self._last_target


class DonchianBreakoutStrategy(Strategy):
    """Turtle-style Donchian channel volatility breakout (long & short)."""

    name = "donchian_breakout"
    description = "Enters breakouts above/below prior N-bar high/low channel; exits on M-bar reverse channel."

    def __init__(self, params: dict[str, Any] | None = None, filters: StrategyFilters | None = None) -> None:
        super().__init__(params=params, filters=filters)
        self._last_target: Literal[-1, 0, 1] = 0

    def reset(self) -> None:
        self._last_target = 0

    @classmethod
    def param_schema(cls) -> dict[str, StrategyParamSpec]:
        return {
            "entry_window": StrategyParamSpec(type="int", default=24, min=5, max=200),
            "exit_window": StrategyParamSpec(type="int", default=12, min=3, max=150),
            "allow_short": StrategyParamSpec(type="bool", default=True),
        }

    def validate_params(self) -> None:
        if int(self.params["exit_window"]) > int(self.params["entry_window"]):
            raise ValueError("donchian_breakout requires exit_window <= entry_window")

    def on_bar(self, view: CausalHistoryView) -> Literal[-1, 0, 1]:
        ew = int(self.params["entry_window"])
        xw = int(self.params["exit_window"])
        allow_short = bool(self.params["allow_short"])

        highs = view.tail("high", ew + 1)
        lows = view.tail("low", ew + 1)
        closes = view.tail("close", ew + 1)
        if len(closes) < ew + 1:
            return 0

        cur_close = float(closes[-1])
        prior_high = float(np.max(highs[:-1]))
        prior_low = float(np.min(lows[:-1]))
        exit_low = float(np.min(lows[-(xw + 1) : -1]))
        exit_high = float(np.max(highs[-(xw + 1) : -1]))

        if self._last_target == 1 and cur_close < exit_low:
            self._last_target = 0
        elif self._last_target == -1 and cur_close > exit_high:
            self._last_target = 0

        if cur_close > prior_high and self.apply_entry_filters(view, 1):
            self._last_target = 1
        elif allow_short and cur_close < prior_low and self.apply_entry_filters(view, -1):
            self._last_target = -1

        return self._last_target


class FundingContrarianStrategy(Strategy):
    """Contrarian perpetuals strategy fading crowded 8h funding-rate extremes."""

    name = "funding_contrarian"
    description = "Shorts when 8h funding rate spikes positive (crowded longs); buys deeply negative funding."

    def __init__(self, params: dict[str, Any] | None = None, filters: StrategyFilters | None = None) -> None:
        super().__init__(params=params, filters=filters)
        self._last_target: Literal[-1, 0, 1] = 0
        self._bars_held: int = 0

    def reset(self) -> None:
        self._last_target = 0
        self._bars_held = 0

    @classmethod
    def param_schema(cls) -> dict[str, StrategyParamSpec]:
        return {
            "funding_threshold": StrategyParamSpec(type="float", default=0.00025, min=0.00005, max=0.005),
            "hold_bars": StrategyParamSpec(type="int", default=16, min=2, max=168),
            "allow_short": StrategyParamSpec(type="bool", default=True),
        }

    def on_bar(self, view: CausalHistoryView) -> Literal[-1, 0, 1]:
        bar = view.current
        thresh = float(self.params["funding_threshold"])
        hold_bars = int(self.params["hold_bars"])
        allow_short = bool(self.params["allow_short"])

        if self._last_target != 0:
            self._bars_held += 1
            if self._bars_held >= hold_bars:
                self._last_target = 0
                self._bars_held = 0

        if bar.is_funding_bar:
            rate = bar.funding_rate
            if rate <= -thresh and self.apply_entry_filters(view, 1):
                self._last_target = 1
                self._bars_held = 0
            elif allow_short and rate >= thresh and self.apply_entry_filters(view, -1):
                self._last_target = -1
                self._bars_held = 0

        return self._last_target


STRATEGY_REGISTRY: dict[str, type[Strategy]] = {
    SmaEmaCrossoverStrategy.name: SmaEmaCrossoverStrategy,
    RsiMeanReversionStrategy.name: RsiMeanReversionStrategy,
    DonchianBreakoutStrategy.name: DonchianBreakoutStrategy,
    FundingContrarianStrategy.name: FundingContrarianStrategy,
}


def create_strategy(
    name: str,
    params: dict[str, Any] | None = None,
    filters: StrategyFilters | dict[str, Any] | None = None,
) -> Strategy:
    """Instantiate a registered built-in strategy by name."""
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGY_REGISTRY)}")
    flt = StrategyFilters(**filters) if isinstance(filters, dict) else filters
    return STRATEGY_REGISTRY[name](params=params, filters=flt)
