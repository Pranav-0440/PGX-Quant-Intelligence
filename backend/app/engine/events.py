"""Typed event classes flowing through the event-driven backtest queue."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal


@dataclass(frozen=True)
class CandleBar:
    """Single closed OHLCV bar plus aligned 8h funding settlement metadata."""

    bar_idx: int
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float
    is_funding_bar: bool = False
    funding_rate: float = 0.0


@dataclass(frozen=True)
class MarketEvent:
    """Emitted by DataFeed when candle t closes."""

    bar: CandleBar


@dataclass(frozen=True)
class SignalEvent:
    """Emitted by Strategy at close of bar t with desired target position direction."""

    bar_idx: int
    ts: datetime
    target_side: Literal[-1, 0, 1]
    reason: str = "signal"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OrderEvent:
    """Emitted by Portfolio/RiskManager to fill at open of bar t+1."""

    bar_idx: int
    ts: datetime
    target_side: Literal[-1, 0, 1]
    target_qty: float | None = None
    is_maker: bool = False
    reason: str = "signal"


@dataclass(frozen=True)
class FillEvent:
    """Emitted by ExecutionSimulator after applying adverse slippage and fees."""

    bar_idx: int
    ts: datetime
    action_side: Literal[-1, 1]  # +1 buy, -1 sell
    qty: float
    raw_price: float
    fill_price: float
    notional: float
    fee: float
    slippage_cost: float
    is_maker: bool
    reason: str


@dataclass(frozen=True)
class FundingEvent:
    """Emitted at 8h funding settlement for an open perpetual position."""

    bar_idx: int
    ts: datetime
    side: Literal[-1, 1]
    qty: float
    mark_price: float
    funding_rate: float
    cash_delta: float  # negative when trader pays funding, positive when received


@dataclass(frozen=True)
class LiquidationEvent:
    """Emitted when an open leveraged position breaches maintenance margin."""

    bar_idx: int
    ts: datetime
    side: Literal[-1, 1]
    qty: float
    entry_price: float
    liq_price: float
    exit_price: float
    equity_before: float
    equity_after: float
    fee: float
