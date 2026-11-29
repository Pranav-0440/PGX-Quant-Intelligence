"""Perpetuals Portfolio & RiskManager: sizing, margin, liquidation, funding, and equity accounting."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from app.engine.events import (
    CandleBar,
    FillEvent,
    FundingEvent,
    LiquidationEvent,
    OrderEvent,
    SignalEvent,
)

SizingMode = Literal["fixed_fractional", "fixed_notional", "volatility_targeted"]


@dataclass
class EngineConfig:
    """Configuration governing costs, leverage, sizing, risk limits, and determinism."""

    initial_capital: float = 10_000.0
    maker_fee_bps: float = 4.0       # 0.04%
    taker_fee_bps: float = 5.0       # 0.05%
    base_slippage_bps: float = 2.0   # 0.02%
    vol_slippage_mult: float = 0.05  # scales slippage with trailing ATR / price
    leverage: float = 1.0            # 1.0 to 10.0
    sizing_mode: SizingMode = "fixed_notional"
    position_fraction: float = 1.0   # fraction of equity (or notional USD if fixed_notional_usd set)
    fixed_notional_usd: float | None = None
    risk_per_trade: float = 0.01     # used by fixed_fractional / volatility_targeted
    target_vol_pct: float = 0.02     # daily/bar vol target fraction for volatility_targeted
    stop_loss_pct: float | None = 0.02
    take_profit_pct: float | None = 0.04
    stop_loss_atr_mult: float | None = None
    max_drawdown_kill_switch: float | None = None
    maintenance_margin_rate: float = 0.005  # 0.5% Binance-style MMR (0.0 disables MMR buffer)
    default_funding_rate: float = 0.0001
    use_maker_for_signal_orders: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if not (1.0 <= self.leverage <= 10.0):
            raise ValueError("leverage must be between 1.0 and 10.0")
        if self.maintenance_margin_rate < 0 or self.maintenance_margin_rate >= 0.5:
            raise ValueError("maintenance_margin_rate must be in [0, 0.5)")


@dataclass
class OpenPosition:
    """Mutable state of an active perpetuals position."""

    side: Literal[-1, 1]
    qty: float
    entry_price: float
    entry_ts: datetime
    entry_bar_idx: int
    margin_locked: float
    entry_fee: float
    entry_slippage_cost: float
    stop_price: float | None
    tp_price: float | None
    entry_regime: str = "unknown"
    funding_paid: float = 0.0
    favorable_price: float = 0.0
    adverse_price: float = 0.0

    def __post_init__(self) -> None:
        if self.favorable_price == 0.0:
            self.favorable_price = self.entry_price
        if self.adverse_price == 0.0:
            self.adverse_price = self.entry_price

    def unrealized_pnl(self, mark_price: float) -> float:
        return self.side * self.qty * (mark_price - self.entry_price)

    def liquidation_price(self, mmr: float) -> float:
        """Isolated-margin linear perpetual liquidation price.

        Long condition: margin + qty*(P - entry) - funding_paid <= mmr * qty * P
        Short condition: margin + qty*(entry - P) - funding_paid <= mmr * qty * P
        """
        eff_margin_per_unit = (self.margin_locked - self.funding_paid) / self.qty
        if self.side == 1:
            denom = 1.0 - mmr
            raw = (self.entry_price - eff_margin_per_unit) / denom
            return max(0.0, raw)
        denom = 1.0 + mmr
        return max(0.0, (self.entry_price + eff_margin_per_unit) / denom)


class PortfolioManager:
    """Tracks wallet cash, margin, liquidation, funding, MAE/MFE, kill-switch, and trade log."""

    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg = cfg
        self.wallet_balance: float = float(cfg.initial_capital)
        self.position: OpenPosition | None = None
        self.peak_equity: float = float(cfg.initial_capital)
        self.halted_by_kill_switch: bool = False
        self.trades: list[dict[str, Any]] = []
        self.funding_events: list[FundingEvent] = []
        self.liquidation_events: list[LiquidationEvent] = []
        self.fills: list[FillEvent] = []
        self.equity_curve: list[dict[str, Any]] = []

    def equity(self, mark_price: float) -> float:
        upnl = self.position.unrealized_pnl(mark_price) if self.position else 0.0
        return self.wallet_balance + upnl

    def free_cash(self) -> float:
        locked = self.position.margin_locked if self.position else 0.0
        return self.wallet_balance - locked

    def position_value(self, mark_price: float) -> float:
        if self.position is None:
            return 0.0
        return self.position.margin_locked + self.position.unrealized_pnl(mark_price)

    def compute_target_qty(
        self,
        expected_price: float,
        trailing_atr: float,
    ) -> float:
        """Compute position quantity in base asset units according to sizing_mode and leverage."""
        eq = max(0.0, self.wallet_balance)
        if eq <= 0.0 or expected_price <= 0.0:
            return 0.0

        taker_rate = (
            self.cfg.maker_fee_bps / 10_000.0
            if self.cfg.use_maker_for_signal_orders
            else self.cfg.taker_fee_bps / 10_000.0
        )
        # Ensure initial margin + entry fee never exceed available equity.
        max_notional = (eq * self.cfg.leverage) / (1.0 + self.cfg.leverage * taker_rate)
        max_notional = min(max_notional, eq * self.cfg.leverage * max(0.0, self.cfg.position_fraction))

        if self.cfg.sizing_mode == "fixed_notional":
            if self.cfg.fixed_notional_usd is not None:
                notional = min(self.cfg.fixed_notional_usd, max_notional)
            else:
                notional = max_notional
        elif self.cfg.sizing_mode == "fixed_fractional":
            stop_dist = self.cfg.stop_loss_pct or 0.02
            if self.cfg.stop_loss_atr_mult and trailing_atr > 0:
                stop_dist = max(1e-4, self.cfg.stop_loss_atr_mult * trailing_atr / expected_price)
            risk_notional = (eq * self.cfg.risk_per_trade) / stop_dist
            notional = min(risk_notional, max_notional)
        elif self.cfg.sizing_mode == "volatility_targeted":
            atr_pct = (trailing_atr / expected_price) if trailing_atr > 0 else 0.01
            atr_pct = max(atr_pct, 1e-4)
            target_notional = (eq * self.cfg.target_vol_pct) / atr_pct
            notional = min(target_notional, max_notional)
        else:
            raise ValueError(f"Unsupported sizing_mode: {self.cfg.sizing_mode}")

        return max(0.0, notional / expected_price)

    def plan_order_for_signal(
        self,
        sig: SignalEvent,
    ) -> OrderEvent | None:
        """Convert Strategy SignalEvent (at close of t) into an OrderEvent (for open of t+1)."""
        if self.halted_by_kill_switch:
            if self.position is not None:
                return OrderEvent(
                    bar_idx=sig.bar_idx + 1,
                    ts=sig.ts,
                    target_side=0,
                    target_qty=0.0,
                    is_maker=False,
                    reason="kill_switch",
                )
            return None

        cur_side = self.position.side if self.position else 0
        if sig.target_side == cur_side:
            return None

        if sig.target_side == 0:
            return OrderEvent(
                bar_idx=sig.bar_idx + 1,
                ts=sig.ts,
                target_side=0,
                target_qty=0.0,
                is_maker=self.cfg.use_maker_for_signal_orders,
                reason=sig.reason,
            )

        return OrderEvent(
            bar_idx=sig.bar_idx + 1,
            ts=sig.ts,
            target_side=sig.target_side,
            target_qty=None,
            is_maker=self.cfg.use_maker_for_signal_orders,
            reason=sig.reason,
        )

    def apply_funding(self, bar: CandleBar) -> FundingEvent | None:
        """Apply 8h funding rate settlement at bar open for an already-open position."""
        if self.position is None or not bar.is_funding_bar:
            return None
        pos = self.position
        notional_mark = pos.qty * bar.open
        # Positive funding_rate: longs pay shorts; negative: shorts pay longs.
        cash_delta = -pos.side * notional_mark * bar.funding_rate
        self.wallet_balance += cash_delta
        pos.funding_paid -= cash_delta
        ev = FundingEvent(
            bar_idx=bar.bar_idx,
            ts=bar.ts,
            side=pos.side,
            qty=pos.qty,
            mark_price=bar.open,
            funding_rate=bar.funding_rate,
            cash_delta=cash_delta,
        )
        self.funding_events.append(ev)
        return ev

    def open_position(
        self,
        fill: FillEvent,
        target_side: Literal[-1, 1],
        trailing_atr: float,
        entry_regime: str,
    ) -> None:
        assert self.position is None
        self.fills.append(fill)
        self.wallet_balance -= fill.fee

        stop_price: float | None = None
        if self.cfg.stop_loss_atr_mult and trailing_atr > 0:
            dist = self.cfg.stop_loss_atr_mult * trailing_atr
            stop_price = (
                fill.fill_price - dist if target_side == 1 else fill.fill_price + dist
            )
        elif self.cfg.stop_loss_pct is not None and self.cfg.stop_loss_pct > 0:
            stop_price = (
                fill.fill_price * (1.0 - self.cfg.stop_loss_pct)
                if target_side == 1
                else fill.fill_price * (1.0 + self.cfg.stop_loss_pct)
            )

        tp_price: float | None = None
        if self.cfg.take_profit_pct is not None and self.cfg.take_profit_pct > 0:
            tp_price = (
                fill.fill_price * (1.0 + self.cfg.take_profit_pct)
                if target_side == 1
                else fill.fill_price * (1.0 - self.cfg.take_profit_pct)
            )

        margin_locked = (fill.qty * fill.fill_price) / self.cfg.leverage
        self.position = OpenPosition(
            side=target_side,
            qty=fill.qty,
            entry_price=fill.fill_price,
            entry_ts=fill.ts,
            entry_bar_idx=fill.bar_idx,
            margin_locked=margin_locked,
            entry_fee=fill.fee,
            entry_slippage_cost=fill.slippage_cost,
            stop_price=stop_price,
            tp_price=tp_price,
            entry_regime=entry_regime,
        )

    def close_position(
        self,
        fill: FillEvent,
        reason: str,
        liq_event: LiquidationEvent | None = None,
    ) -> dict[str, Any]:
        assert self.position is not None
        pos = self.position
        self.fills.append(fill)

        gross_pnl = pos.side * pos.qty * (fill.fill_price - pos.entry_price)
        self.wallet_balance += gross_pnl - fill.fee
        net_pnl = gross_pnl - pos.entry_fee - fill.fee - pos.funding_paid
        total_fees = pos.entry_fee + fill.fee
        total_slippage = pos.entry_slippage_cost + fill.slippage_cost

        # Compute directional MAE / MFE relative to entry price
        if pos.side == 1:
            mae = (pos.adverse_price - pos.entry_price) / pos.entry_price
            mfe = (pos.favorable_price - pos.entry_price) / pos.entry_price
        else:
            mae = (pos.entry_price - pos.adverse_price) / pos.entry_price
            mfe = (pos.entry_price - pos.favorable_price) / pos.entry_price

        hold_hours = (fill.ts - pos.entry_ts).total_seconds() / 3600.0
        trade_rec = {
            "side": "long" if pos.side == 1 else "short",
            "entry_ts": pos.entry_ts,
            "exit_ts": fill.ts,
            "entry_price": pos.entry_price,
            "exit_price": fill.fill_price,
            "qty": pos.qty,
            "leverage": self.cfg.leverage,
            "fees": total_fees,
            "slippage_cost": total_slippage,
            "funding_paid": pos.funding_paid,
            "gross_pnl": gross_pnl,
            "pnl": net_pnl,
            "return_on_margin": net_pnl / pos.margin_locked if pos.margin_locked > 0 else 0.0,
            "mae": mae,
            "mfe": mfe,
            "holding_hours": hold_hours,
            "holding_bars": fill.bar_idx - pos.entry_bar_idx,
            "regime_at_entry": pos.entry_regime,
            "reason": reason,
            "liquidated": liq_event is not None,
        }
        self.trades.append(trade_rec)
        if liq_event is not None:
            self.liquidation_events.append(liq_event)
        self.position = None
        return trade_rec

    def update_intrabar_extremes(self, bar: CandleBar) -> None:
        if self.position is None:
            return
        pos = self.position
        if pos.side == 1:
            pos.favorable_price = max(pos.favorable_price, bar.high)
            pos.adverse_price = min(pos.adverse_price, bar.low)
        else:
            pos.favorable_price = min(pos.favorable_price, bar.low)
            pos.adverse_price = max(pos.adverse_price, bar.high)

    def mark_to_market(self, bar: CandleBar) -> float:
        eq = self.equity(bar.close)
        self.peak_equity = max(self.peak_equity, eq)
        dd = (self.peak_equity - eq) / self.peak_equity if self.peak_equity > 0 else 0.0
        if (
            self.cfg.max_drawdown_kill_switch is not None
            and dd >= self.cfg.max_drawdown_kill_switch
        ):
            self.halted_by_kill_switch = True

        self.equity_curve.append(
            {
                "ts": bar.ts,
                "equity": eq,
                "wallet_balance": self.wallet_balance,
                "free_cash": self.free_cash(),
                "position_value": self.position_value(bar.close),
                "drawdown": dd,
            }
        )
        return eq
