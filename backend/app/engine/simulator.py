"""ExecutionSimulator: adverse slippage, maker/taker fees, stop/TP priority, and liquidation checks."""

from __future__ import annotations

from typing import Literal

from app.engine.events import CandleBar, FillEvent, LiquidationEvent
from app.engine.portfolio import EngineConfig, OpenPosition


class ExecutionSimulator:
    """Simulates realistic order fills, stop/TP tie-breaking, and isolated margin liquidation."""

    def __init__(self, cfg: EngineConfig) -> None:
        self.cfg = cfg

    def slippage_fraction(self, raw_price: float, trailing_atr: float) -> float:
        """Compute total adverse slippage fraction = base_bps + volatility-scaled ATR component.

        Non-obvious design choice: Volatility scaling uses strictly causal trailing ATR
        computed from closed bars <= t-1, preventing bar t's future high/low range from
        leaking into bar t's open fill price.
        """
        base = self.cfg.base_slippage_bps / 10_000.0
        if raw_price <= 0.0 or trailing_atr <= 0.0:
            return base
        vol_comp = self.cfg.vol_slippage_mult * (trailing_atr / raw_price)
        return base + vol_comp

    def fee_rate(self, is_maker: bool) -> float:
        bps = self.cfg.maker_fee_bps if is_maker else self.cfg.taker_fee_bps
        return bps / 10_000.0

    def execute_fill(
        self,
        bar_idx: int,
        ts,
        action_side: Literal[-1, 1],
        qty: float,
        raw_price: float,
        trailing_atr: float,
        is_maker: bool,
        reason: str,
    ) -> FillEvent:
        """Apply adverse slippage and fee model to produce a FillEvent."""
        slip_frac = self.slippage_fraction(raw_price, trailing_atr)
        # Buying pays higher; selling receives lower.
        fill_price = raw_price * (1.0 + action_side * slip_frac)
        slippage_cost = abs(fill_price - raw_price) * qty
        notional = qty * fill_price
        fee = notional * self.fee_rate(is_maker)
        return FillEvent(
            bar_idx=bar_idx,
            ts=ts,
            action_side=action_side,
            qty=qty,
            raw_price=raw_price,
            fill_price=fill_price,
            notional=notional,
            fee=fee,
            slippage_cost=slippage_cost,
            is_maker=is_maker,
            reason=reason,
        )

    def check_intrabar_exit(
        self,
        bar: CandleBar,
        pos: OpenPosition,
        trailing_atr: float,
        equity_before: float,
    ) -> tuple[FillEvent, str, LiquidationEvent | None] | None:
        """Check liquidation first, then conservative stop-loss, then take-profit inside bar.

        Priority order (most conservative when intrabar tick path is unknown):
        1. Gap liquidation at open -> intrabar liquidation at liq_price
        2. Gap stop at open -> intrabar stop at stop_price
        3. Gap take-profit at open -> intrabar take-profit at tp_price
        """
        exit_action: Literal[-1, 1] = -1 if pos.side == 1 else 1
        liq_px = pos.liquidation_price(self.cfg.maintenance_margin_rate)

        # 1. Liquidation check (only meaningful when leverage > 1 or equity exhausted)
        if self.cfg.leverage > 1.0 or liq_px > 0.0:
            if pos.side == 1:
                if bar.open <= liq_px:
                    fill = self.execute_fill(
                        bar.bar_idx, bar.ts, exit_action, pos.qty, bar.open, trailing_atr, False, "liquidation_gap"
                    )
                    eq_after = equity_before - pos.unrealized_pnl(bar.close)  # approximate snapshot
                    liq_ev = LiquidationEvent(
                        bar.bar_idx, bar.ts, pos.side, pos.qty, pos.entry_price, liq_px, fill.fill_price, equity_before, eq_after, fill.fee
                    )
                    return fill, "liquidation_gap", liq_ev
                if bar.low <= liq_px:
                    fill = self.execute_fill(
                        bar.bar_idx, bar.ts, exit_action, pos.qty, liq_px, trailing_atr, False, "liquidation"
                    )
                    eq_after = equity_before + pos.side * pos.qty * (fill.fill_price - bar.close) - fill.fee
                    liq_ev = LiquidationEvent(
                        bar.bar_idx, bar.ts, pos.side, pos.qty, pos.entry_price, liq_px, fill.fill_price, equity_before, eq_after, fill.fee
                    )
                    return fill, "liquidation", liq_ev
            else:
                if bar.open >= liq_px:
                    fill = self.execute_fill(
                        bar.bar_idx, bar.ts, exit_action, pos.qty, bar.open, trailing_atr, False, "liquidation_gap"
                    )
                    eq_after = equity_before - fill.fee
                    liq_ev = LiquidationEvent(
                        bar.bar_idx, bar.ts, pos.side, pos.qty, pos.entry_price, liq_px, fill.fill_price, equity_before, eq_after, fill.fee
                    )
                    return fill, "liquidation_gap", liq_ev
                if bar.high >= liq_px:
                    fill = self.execute_fill(
                        bar.bar_idx, bar.ts, exit_action, pos.qty, liq_px, trailing_atr, False, "liquidation"
                    )
                    eq_after = equity_before - fill.fee
                    liq_ev = LiquidationEvent(
                        bar.bar_idx, bar.ts, pos.side, pos.qty, pos.entry_price, liq_px, fill.fill_price, equity_before, eq_after, fill.fee
                    )
                    return fill, "liquidation", liq_ev

        # 2. Stop-loss check (checked BEFORE take-profit)
        if pos.stop_price is not None:
            if pos.side == 1:
                if bar.open <= pos.stop_price:
                    return (
                        self.execute_fill(
                            bar.bar_idx, bar.ts, exit_action, pos.qty, bar.open, trailing_atr, False, "stop_gap"
                        ),
                        "stop_gap",
                        None,
                    )
                if bar.low <= pos.stop_price:
                    return (
                        self.execute_fill(
                            bar.bar_idx, bar.ts, exit_action, pos.qty, pos.stop_price, trailing_atr, False, "stop"
                        ),
                        "stop",
                        None,
                    )
            else:
                if bar.open >= pos.stop_price:
                    return (
                        self.execute_fill(
                            bar.bar_idx, bar.ts, exit_action, pos.qty, bar.open, trailing_atr, False, "stop_gap"
                        ),
                        "stop_gap",
                        None,
                    )
                if bar.high >= pos.stop_price:
                    return (
                        self.execute_fill(
                            bar.bar_idx, bar.ts, exit_action, pos.qty, pos.stop_price, trailing_atr, False, "stop"
                        ),
                        "stop",
                        None,
                    )

        # 3. Take-profit check
        if pos.tp_price is not None:
            if pos.side == 1:
                if bar.open >= pos.tp_price:
                    return (
                        self.execute_fill(
                            bar.bar_idx, bar.ts, exit_action, pos.qty, bar.open, trailing_atr, False, "tp_gap"
                        ),
                        "tp_gap",
                        None,
                    )
                if bar.high >= pos.tp_price:
                    return (
                        self.execute_fill(
                            bar.bar_idx, bar.ts, exit_action, pos.qty, pos.tp_price, trailing_atr, False, "tp"
                        ),
                        "tp",
                        None,
                    )
            else:
                if bar.open <= pos.tp_price:
                    return (
                        self.execute_fill(
                            bar.bar_idx, bar.ts, exit_action, pos.qty, bar.open, trailing_atr, False, "tp_gap"
                        ),
                        "tp_gap",
                        None,
                    )
                if bar.low <= pos.tp_price:
                    return (
                        self.execute_fill(
                            bar.bar_idx, bar.ts, exit_action, pos.qty, pos.tp_price, trailing_atr, False, "tp"
                        ),
                        "tp",
                        None,
                    )

        return None
