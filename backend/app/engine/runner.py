"""Event-driven backtest runner orchestrating DataFeed -> Strategy -> Portfolio -> Simulator -> Metrics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import pandas as pd

from app.engine.data_feed import CausalDataFeed
from app.engine.events import (
    FundingEvent,
    LiquidationEvent,
    MarketEvent,
    OrderEvent,
    SignalEvent,
)
from app.engine.metrics import compute_metrics
from app.engine.portfolio import EngineConfig, PortfolioManager
from app.engine.regime import CausalRegimeTracker
from app.engine.simulator import ExecutionSimulator
from app.strategies.base import Strategy


@dataclass
class BacktestResult:
    """Complete deterministic simulation output."""

    metrics: dict[str, Any]
    trades: list[dict[str, Any]]
    equity_curve: list[dict[str, Any]]
    funding_events: list[FundingEvent]
    liquidation_events: list[LiquidationEvent]
    halted_by_kill_switch: bool


def run_backtest(
    df: pd.DataFrame,
    strategy: Strategy,
    cfg: EngineConfig,
    timeframe: str = "1h",
) -> BacktestResult:
    """Run deterministic event-driven backtest over OHLCV + aligned 8h funding DataFrame.

    Event queue cycle per closed bar t:
    1. DataFeed pushes MarketEvent(bar_t) onto the event queue.
    2. Funding settlement (if bar_t is an 8h funding bar) updates open position cash.
    3. Pending OrderEvent queued from bar t-1 fills at bar_t.open.
    4. Intrabar liquidation -> stop-loss -> take-profit checks execute on bar_t.
    5. Portfolio marks equity to market at bar_t.close and checks DD kill-switch.
    6. Strategy receives CausalHistoryView(0..t) and emits SignalEvent onto the queue.
    7. Portfolio translates SignalEvent into a pending OrderEvent for bar t+1.open.
    """
    feed = CausalDataFeed(df)
    portfolio = PortfolioManager(cfg)
    simulator = ExecutionSimulator(cfg)
    regime_tracker = CausalRegimeTracker()

    queue: deque[Any] = deque()
    pending_order: OrderEvent | None = None
    trailing_atr = 0.0
    current_regime = "range_mid_vol"

    strategy.reset()

    n_bars = len(feed)
    for i in range(n_bars):
        feed.enqueue_bar(i, queue)

        while queue:
            ev = queue.popleft()

            if isinstance(ev, MarketEvent):
                bar = ev.bar

                # 1) 8h Funding settlement on positions held entering bar t
                portfolio.apply_funding(bar)

                # 2) Fill pending order signaled at close of bar t-1 at bar_t.open
                if pending_order is not None:
                    if portfolio.position is not None and pending_order.target_side != portfolio.position.side:
                        exit_action = -1 if portfolio.position.side == 1 else 1
                        close_fill = simulator.execute_fill(
                            bar_idx=bar.bar_idx,
                            ts=bar.ts,
                            action_side=exit_action,  # type: ignore[arg-type]
                            qty=portfolio.position.qty,
                            raw_price=bar.open,
                            trailing_atr=trailing_atr,
                            is_maker=pending_order.is_maker,
                            reason=pending_order.reason,
                        )
                        portfolio.close_position(close_fill, reason=pending_order.reason)

                    if (
                        portfolio.position is None
                        and pending_order.target_side in (-1, 1)
                        and not portfolio.halted_by_kill_switch
                    ):
                        slip_frac = simulator.slippage_fraction(bar.open, trailing_atr)
                        expected_fill_px = bar.open * (1.0 + pending_order.target_side * slip_frac)
                        qty = (
                            pending_order.target_qty
                            if pending_order.target_qty is not None
                            else portfolio.compute_target_qty(expected_fill_px, trailing_atr)
                        )
                        if qty > 0.0:
                            entry_fill = simulator.execute_fill(
                                bar_idx=bar.bar_idx,
                                ts=bar.ts,
                                action_side=pending_order.target_side,  # type: ignore[arg-type]
                                qty=qty,
                                raw_price=bar.open,
                                trailing_atr=trailing_atr,
                                is_maker=pending_order.is_maker,
                                reason=pending_order.reason,
                            )
                            portfolio.open_position(
                                entry_fill,
                                target_side=pending_order.target_side,  # type: ignore[arg-type]
                                trailing_atr=trailing_atr,
                                entry_regime=current_regime,
                            )
                    pending_order = None

                # 3) Intrabar liquidation / stop-loss / take-profit checks
                if portfolio.position is not None:
                    eq_before = portfolio.equity(bar.open)
                    exit_hit = simulator.check_intrabar_exit(
                        bar, portfolio.position, trailing_atr, eq_before
                    )
                    if exit_hit is not None:
                        fill, reason, liq_ev = exit_hit
                        # Update MAE/MFE up to the exit fill price before closing
                        pos = portfolio.position
                        if pos.side == 1:
                            pos.adverse_price = min(pos.adverse_price, fill.fill_price)
                            pos.favorable_price = max(pos.favorable_price, fill.fill_price)
                        else:
                            pos.adverse_price = max(pos.adverse_price, fill.fill_price)
                            pos.favorable_price = min(pos.favorable_price, fill.fill_price)
                        portfolio.close_position(fill, reason=reason, liq_event=liq_ev)
                    else:
                        portfolio.update_intrabar_extremes(bar)

                # 4) Update causal ATR & regime with closed bar_i, mark equity to market
                trailing_atr, current_regime = regime_tracker.update(bar.high, bar.low, bar.close)
                portfolio.mark_to_market(bar)

                # 5) Strategy decision at close of bar_i -> enqueues SignalEvent for bar i+1
                view = feed.history_view(i)
                raw_sig = strategy.on_bar(view)
                if isinstance(raw_sig, SignalEvent):
                    queue.append(raw_sig)
                else:
                    queue.append(
                        SignalEvent(
                            bar_idx=i,
                            ts=bar.ts,
                            target_side=int(raw_sig),  # type: ignore[arg-type]
                            reason="signal",
                        )
                    )

            elif isinstance(ev, SignalEvent):
                # Do not schedule an order past the final available bar
                if ev.bar_idx < n_bars - 1:
                    pending_order = portfolio.plan_order_for_signal(ev)

    # Close any remaining open position at final close so equity and trade PnL reconcile identically.
    if portfolio.position is not None:
        last_bar = feed.bar(n_bars - 1)
        exit_action = -1 if portfolio.position.side == 1 else 1
        end_fill = simulator.execute_fill(
            bar_idx=last_bar.bar_idx,
            ts=last_bar.ts,
            action_side=exit_action,  # type: ignore[arg-type]
            qty=portfolio.position.qty,
            raw_price=last_bar.close,
            trailing_atr=trailing_atr,
            is_maker=False,
            reason="end_of_data",
        )
        portfolio.close_position(end_fill, reason="end_of_data")
        # Sync final equity snapshot to post-close wallet cash
        last_eq = portfolio.equity_curve[-1]
        last_eq["equity"] = portfolio.wallet_balance
        last_eq["wallet_balance"] = portfolio.wallet_balance
        last_eq["free_cash"] = portfolio.free_cash()
        last_eq["position_value"] = 0.0
        portfolio.peak_equity = max(portfolio.peak_equity, portfolio.wallet_balance)
        last_eq["drawdown"] = (
            (portfolio.peak_equity - portfolio.wallet_balance) / portfolio.peak_equity
            if portfolio.peak_equity > 0
            else 0.0
        )

    metrics = compute_metrics(
        equity_curve=portfolio.equity_curve,
        trades=portfolio.trades,
        candles=df,
        timeframe=timeframe,
        initial_capital=cfg.initial_capital,
        liquidation_count=len(portfolio.liquidation_events),
    )

    return BacktestResult(
        metrics=metrics,
        trades=portfolio.trades,
        equity_curve=portfolio.equity_curve,
        funding_events=portfolio.funding_events,
        liquidation_events=portfolio.liquidation_events,
        halted_by_kill_switch=portfolio.halted_by_kill_switch,
    )
