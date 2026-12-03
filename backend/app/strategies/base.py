"""Strategy base interface, parameter schema, and whitelisted runtime filters.

Custom Python Strategy Example:
    from app.strategies.base import Strategy, StrategyParamSpec

    class MyCustomStrategy(Strategy):
        name = "my_custom"
        description = "Example custom strategy"

        @classmethod
        def param_schema(cls) -> dict[str, StrategyParamSpec]:
            return {"lookback": StrategyParamSpec(type="int", default=20, min=5, max=200)}

        def on_bar(self, view):
            closes = view.tail("close", self.params["lookback"])
            if len(closes) < self.params["lookback"]:
                return 0
            return 1 if closes[-1] > closes[:-1].mean() else 0
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from app.strategies.indicators import adx_last, atr_series, ema_series

if TYPE_CHECKING:
    from app.engine.data_feed import CausalHistoryView
    from app.engine.events import SignalEvent


class StrategyParamSpec(BaseModel):
    """Typed parameter schema exposed to API, optimizer, and AI Critic whitelist."""

    type: Literal["int", "float", "bool", "enum"]
    default: int | float | bool | str
    min: float | None = None
    max: float | None = None
    choices: list[str] | None = None
    description: str = ""


class StrategyFilters(BaseModel):
    """Whitelisted structural filters controllable by the AI Critic Agent."""

    trend_filter_ema: int = Field(default=0, ge=0, le=400)
    adx_min: float = Field(default=0.0, ge=0.0, le=60.0)
    max_atr_pct: float = Field(default=0.0, ge=0.0, le=0.5)
    min_atr_pct: float = Field(default=0.0, ge=0.0, le=0.2)


class Strategy(ABC):
    """Abstract base class for strictly causal strategies."""

    name: str = "base"
    description: str = ""

    def __init__(self, params: dict[str, Any] | None = None, filters: StrategyFilters | None = None) -> None:
        schema = self.param_schema()
        resolved: dict[str, Any] = {k: spec.default for k, spec in schema.items()}
        if params:
            for k, v in params.items():
                if k not in schema:
                    raise ValueError(f"Unknown parameter '{k}' for strategy '{self.name}'")
                spec = schema[k]
                if spec.type == "int":
                    cast_v: Any = int(v)
                elif spec.type == "float":
                    cast_v = float(v)
                elif spec.type == "bool":
                    cast_v = bool(v)
                else:
                    cast_v = str(v)
                if spec.min is not None and isinstance(cast_v, (int, float)) and cast_v < spec.min:
                    raise ValueError(f"Parameter '{k}={cast_v}' below minimum {spec.min}")
                if spec.max is not None and isinstance(cast_v, (int, float)) and cast_v > spec.max:
                    raise ValueError(f"Parameter '{k}={cast_v}' above maximum {spec.max}")
                if spec.choices is not None and cast_v not in spec.choices:
                    raise ValueError(f"Parameter '{k}={cast_v}' not in {spec.choices}")
                resolved[k] = cast_v

        self.params = resolved
        self.filters = filters or StrategyFilters()
        self.validate_params()

    @classmethod
    @abstractmethod
    def param_schema(cls) -> dict[str, StrategyParamSpec]:
        """Declare tunable parameter schema."""

    def validate_params(self) -> None:
        """Override to validate cross-parameter invariants (e.g., fast < slow)."""

    def reset(self) -> None:
        """Reset any internal per-run stateful trackers."""

    @abstractmethod
    def on_bar(self, view: CausalHistoryView) -> SignalEvent | Literal[-1, 0, 1]:
        """Evaluate signal at close of bar t using strictly causal view [0..t]."""

    def apply_entry_filters(self, view: CausalHistoryView, side: Literal[-1, 1]) -> bool:
        """Gate new entries through optional whitelisted trend / volatility filters."""
        f = self.filters
        if f.trend_filter_ema > 0:
            closes = view.tail("close", f.trend_filter_ema + 5)
            if len(closes) < f.trend_filter_ema:
                return False
            ema_val = float(ema_series(closes, f.trend_filter_ema)[-1])
            cur_close = float(closes[-1])
            if side == 1 and cur_close <= ema_val:
                return False
            if side == -1 and cur_close >= ema_val:
                return False

        if f.adx_min > 0.0:
            win = 60
            h = view.tail("high", win)
            l = view.tail("low", win)
            c = view.tail("close", win)
            if len(c) < 28 or adx_last(h, l, c, 14) < f.adx_min:
                return False

        if f.max_atr_pct > 0.0 or f.min_atr_pct > 0.0:
            h = view.tail("high", 40)
            l = view.tail("low", 40)
            c = view.tail("close", 40)
            if len(c) < 15:
                return False
            atr_val = float(atr_series(h, l, c, 14)[-1])
            atr_pct = atr_val / float(c[-1]) if float(c[-1]) > 0.0 else 0.0
            if f.max_atr_pct > 0.0 and atr_pct > f.max_atr_pct:
                return False
            if f.min_atr_pct > 0.0 and atr_pct < f.min_atr_pct:
                return False

        return True
