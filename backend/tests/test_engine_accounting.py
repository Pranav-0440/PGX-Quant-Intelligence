"""Phase 2 credibility tests: FutureLeakStrategy, next-bar-open fills, hand-computed fees/slippage,
PnL & equity reconciliation, leveraged long/short liquidation, 8h funding, and determinism.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
import pytest

from app.engine.data_feed import CausalHistoryView, LookAheadViolationError
from app.engine.portfolio import EngineConfig
from app.engine.runner import run_backtest
from app.strategies.base import Strategy, StrategyParamSpec
from app.strategies.builtins import (
    DonchianBreakoutStrategy,
    FundingContrarianStrategy,
    RsiMeanReversionStrategy,
    SmaEmaCrossoverStrategy,
)


def _make_bars(
    rows: list[tuple[float, float, float, float]],
    funding_bars: dict[int, float] | None = None,
) -> pd.DataFrame:
    ts = pd.date_range("2025-01-01 00:00:00", periods=len(rows), freq="1h", tz="UTC")
    is_f = [False] * len(rows)
    rates = [0.0] * len(rows)
    if funding_bars:
        for idx, rate in funding_bars.items():
            is_f[idx] = True
            rates[idx] = rate
    return pd.DataFrame(
        {
            "ts": ts,
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
            "volume": [1000.0] * len(rows),
            "quote_volume": [100_000.0] * len(rows),
            "is_funding_bar": is_f,
            "funding_rate": rates,
        }
    )


class FutureLeakStrategy(Strategy):
    """Deliberately cheating test-only strategy attempting to read bar t+1."""

    name = "future_leak_test"

    @classmethod
    def param_schema(cls) -> dict[str, StrategyParamSpec]:
        return {}

    def on_bar(self, view: CausalHistoryView) -> Literal[-1, 0, 1]:
        # Attempt to read next candle's close via peek(+1) -> must be blocked by DataFeed!
        future_bar = view.peek(1)
        return 1 if future_bar.close > view.current.close else -1


class SequenceStrategy(Strategy):
    """Test helper emitting a predefined target signal sequence at bar close."""

    name = "sequence_test"

    def __init__(self, seq: list[int]) -> None:
        super().__init__(params={})
        self._seq = seq

    @classmethod
    def param_schema(cls) -> dict[str, StrategyParamSpec]:
        return {}

    def on_bar(self, view: CausalHistoryView) -> Literal[-1, 0, 1]:
        return int(self._seq[view.bar_idx])  # type: ignore[return-value]


def test_future_leak_strategy_is_blocked_by_data_feed() -> None:
    df = _make_bars([(100, 101, 99, 100), (101, 102, 100, 101), (102, 103, 101, 102)])
    cfg = EngineConfig()
    with pytest.raises(LookAheadViolationError, match="Look-ahead blocked"):
        run_backtest(df, FutureLeakStrategy(), cfg)


def test_causal_history_view_truncates_df_and_blocks_future_bar_at() -> None:
    df = _make_bars([(100, 101, 99, 100), (105, 106, 104, 105), (110, 111, 109, 110)])
    from app.engine.data_feed import CausalDataFeed

    feed = CausalDataFeed(df)
    view_at_0 = feed.history_view(0)
    assert len(view_at_0.df) == 1
    assert len(view_at_0.tail("close")) == 1
    with pytest.raises(LookAheadViolationError):
        view_at_0.bar_at(1)


def test_fills_occur_at_next_bar_open() -> None:
    """Signal emitted at bar 0 close (close=100) must fill at bar 1 open (open=105), not bar 0 close."""
    df = _make_bars(
        [
            (99.0, 101.0, 98.0, 100.0),   # bar 0: close signal +1
            (105.0, 106.0, 104.0, 105.0), # bar 1: fills at open 105.0; close signal 0
            (110.0, 111.0, 109.0, 110.0), # bar 2: exits at open 110.0
        ]
    )
    cfg = EngineConfig(
        initial_capital=10_000.0,
        maker_fee_bps=0.0,
        taker_fee_bps=0.0,
        base_slippage_bps=0.0,
        vol_slippage_mult=0.0,
        stop_loss_pct=None,
        take_profit_pct=None,
    )
    res = run_backtest(df, SequenceStrategy([1, 0, 0]), cfg)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t["entry_ts"] == df.loc[1, "ts"]
    assert t["exit_ts"] == df.loc[2, "ts"]
    assert t["entry_price"] == pytest.approx(105.0)
    assert t["exit_price"] == pytest.approx(110.0)


def test_hand_computed_three_trades_fees_slippage_and_reconciliation() -> None:
    """Hand-computed 3-trade example checking maker/taker fees, base + ATR slippage, and exact reconciliation.

    Setup (EngineConfig):
    - initial_capital = 10,000.00
    - taker_fee_bps = 10.0 (0.001 = 0.10%), maker_fee_bps = 4.0 (0.0004)
    - base_slippage_bps = 10.0 (0.001 = 0.10%), vol_slippage_mult = 0.0 (isolated first; ATR tested below)
    - leverage = 1.0, fixed_notional (100% equity), stop_loss_pct = 0.02, take_profit_pct = 0.04
    - use_maker_for_signal_orders = False -> all orders pay taker_fee = 0.001

    Hand Calculation:
    Trade 1 (Long TP):
      - Bar 0 close signal = +1 -> enters at Bar 1 open = 100.0
      - entry_px = 100.0 * (1 + 0.001) = 100.10
      - qty = 10,000 / (100.10 * 1.001) = 99.80029960049940
      - fee_in = qty * 100.10 * 0.001 = 9.99000999000999
      - stop = 100.10 * 0.98 = 98.098, tp = 100.10 * 1.04 = 104.104
      - Bar 2 high = 106.0 hits TP (104.104):
        exit_px = 104.104 * (1 - 0.001) = 103.999896
        fee_out = qty * 103.999896 * 0.001
        gross_1 = qty * (103.999896 - 100.10)
        pnl_1 = gross_1 - fee_in - fee_out
        wallet_1 = 10,000 + pnl_1

    Trade 2 (Short Stop):
      - Bar 3 close signal = -1 -> enters short at Bar 4 open = 100.0
      - entry_px_2 = 100.0 * (1 - 0.001) = 99.90 (selling pays adverse downward slippage)
      - qty_2 = wallet_1 / (99.90 * 1.001)
      - stop_2 = 99.90 * 1.02 = 101.898, tp_2 = 99.90 * 0.96 = 95.904
      - Bar 4 high = 103.0 hits stop_2 (101.898) on entry bar!
        exit_px_2 = 101.898 * (1 + 0.001) = 101.999898 (buying back pays upward slippage)
        gross_2 = -1 * qty_2 * (101.999898 - 99.90)
        pnl_2 = gross_2 - fee_in_2 - fee_out_2
        wallet_2 = wallet_1 + pnl_2

    Trade 3 (Long Signal Exit):
      - Bar 5 close signal = +1 -> enters long at Bar 6 open = 100.0
      - Bar 6 close signal = 0 -> exits at Bar 7 open = 102.0
      - entry_px_3 = 100.10, exit_px_3 = 102.0 * (1 - 0.001) = 101.898
      - pnl_3 = qty_3 * (101.898 - 100.10) - fee_in_3 - fee_out_3
      - final_equity = wallet_2 + pnl_3
    """
    df = _make_bars(
        [
            (100.0, 100.5, 99.5, 100.0),   # 0: sig +1
            (100.0, 101.0, 99.0, 100.5),   # 1: fill long @ 100.10
            (101.0, 106.0, 100.5, 105.0),  # 2: TP @ 104.104
            (104.0, 104.5, 103.5, 104.0),  # 3: sig -1
            (100.0, 103.0, 99.5, 102.0),   # 4: fill short @ 99.90, same-bar stop @ 101.898
            (102.0, 102.5, 101.5, 102.0),  # 5: sig +1
            (100.0, 101.5, 99.5, 101.0),   # 6: fill long @ 100.10, sig 0
            (102.0, 102.5, 101.5, 102.0),  # 7: signal exit @ 102.0 open
        ]
    )
    cfg = EngineConfig(
        initial_capital=10_000.0,
        maker_fee_bps=4.0,
        taker_fee_bps=10.0,
        base_slippage_bps=10.0,
        vol_slippage_mult=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        position_fraction=1.0,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
        maintenance_margin_rate=0.0,
    )
    res = run_backtest(df, SequenceStrategy([1, 1, 0, -1, 0, 1, 0, 0]), cfg)
    assert len(res.trades) == 3
    assert [t["reason"] for t in res.trades] == ["tp", "stop", "signal"]

    fee_r = 0.001
    slip_r = 0.001
    w = 10_000.0

    # Trade 1 check
    p1_in = 100.0 * (1 + slip_r)
    q1 = w / (p1_in * (1 + fee_r))
    p1_out = (p1_in * 1.04) * (1 - slip_r)
    pnl1 = q1 * (p1_out - p1_in) - q1 * p1_in * fee_r - q1 * p1_out * fee_r
    w += pnl1

    # Trade 2 check (short)
    p2_in = 100.0 * (1 - slip_r)
    q2 = w / (p2_in * (1 + fee_r))
    p2_out = (p2_in * 1.02) * (1 + slip_r)
    pnl2 = -q2 * (p2_out - p2_in) - q2 * p2_in * fee_r - q2 * p2_out * fee_r
    w += pnl2

    # Trade 3 check (long signal exit)
    p3_in = 100.0 * (1 + slip_r)
    q3 = w / (p3_in * (1 + fee_r))
    p3_out = 102.0 * (1 - slip_r)
    pnl3 = q3 * (p3_out - p3_in) - q3 * p3_in * fee_r - q3 * p3_out * fee_r
    w += pnl3

    assert res.trades[0]["pnl"] == pytest.approx(pnl1, abs=1e-8)
    assert res.trades[1]["pnl"] == pytest.approx(pnl2, abs=1e-8)
    assert res.trades[2]["pnl"] == pytest.approx(pnl3, abs=1e-8)

    # Exact bar-by-bar equity reconciliation: equity == free_cash + position_value
    for pt in res.equity_curve:
        assert pt["equity"] == pytest.approx(pt["free_cash"] + pt["position_value"], abs=1e-8)

    # Sum of trade PnL equals final equity minus initial capital
    assert sum(t["pnl"] for t in res.trades) == pytest.approx(
        res.metrics["final_equity"] - cfg.initial_capital, abs=1e-8
    )


def test_volatility_scaled_slippage_and_maker_fees() -> None:
    """Verify causal ATR-scaled slippage increases fill slippage on volatile bars and maker fee applies."""
    df = _make_bars(
        [
            (100.0, 105.0, 95.0, 100.0),  # bar 0: TR = 10 -> ATR = 10
            (100.0, 105.0, 95.0, 100.0),  # bar 1: ATR = 10; signal +1
            (100.0, 101.0, 99.0, 100.0),  # bar 2: entry @ open 100.0 with trailing ATR=10
            (100.0, 101.0, 99.0, 100.0),  # bar 3: end_of_data close @ 100.0
        ]
    )
    cfg = EngineConfig(
        initial_capital=10_000.0,
        maker_fee_bps=4.0,
        taker_fee_bps=10.0,
        base_slippage_bps=2.0,
        vol_slippage_mult=0.10,  # 0.10 * (10 / 100) = 0.01 -> total slip = 0.0002 + 0.01 = 0.0102
        use_maker_for_signal_orders=True,
        stop_loss_pct=None,
        take_profit_pct=None,
    )
    res = run_backtest(df, SequenceStrategy([0, 1, 1, 1]), cfg)
    t = res.trades[0]
    assert t["reason"] == "end_of_data"
    assert t["entry_price"] == pytest.approx(100.0 * (1.0 + 0.0002 + 0.01), abs=1e-8)
    # Maker fee 4 bps on entry, taker fee 10 bps on end_of_data close
    expected_fees = t["qty"] * t["entry_price"] * 0.0004 + t["qty"] * t["exit_price"] * 0.0010
    assert t["fees"] == pytest.approx(expected_fees, abs=1e-8)


def test_liquidation_exact_trigger_for_leveraged_long_and_short() -> None:
    """Hand-computed 10x leveraged Long and 10x leveraged Short liquidation prices.

    Formula (mmr = 0.005, leverage = 10.0, slippage = 0, fees = 0):
    - Long liq_price  = entry * (1 - 1/10) / (1 - 0.005) = 100 * 0.90 / 0.995 = 90.4522613065...
    - Short liq_price = entry * (1 + 1/10) / (1 + 0.005) = 100 * 1.10 / 1.005 = 109.4527363184...
    """
    cfg = EngineConfig(
        initial_capital=1_000.0,
        maker_fee_bps=0.0,
        taker_fee_bps=0.0,
        base_slippage_bps=0.0,
        vol_slippage_mult=0.0,
        leverage=10.0,
        sizing_mode="fixed_notional",
        position_fraction=1.0,
        stop_loss_pct=None,  # disable SL so liquidation triggers directly
        take_profit_pct=None,
        maintenance_margin_rate=0.005,
    )

    # 1) Leveraged Long liquidation: bar 2 low = 90.40 <= 90.45226...
    df_long = _make_bars(
        [
            (100.0, 100.5, 99.5, 100.0),
            (100.0, 101.0, 95.0, 96.0),   # safe (95 > 90.452)
            (96.0, 96.5, 90.40, 91.0),    # hits long liq price!
        ]
    )
    res_l = run_backtest(df_long, SequenceStrategy([1, 1, 1]), cfg)
    assert len(res_l.liquidation_events) == 1
    liq_l = res_l.liquidation_events[0]
    expected_long_liq = 100.0 * 0.90 / 0.995
    assert liq_l.liq_price == pytest.approx(expected_long_liq, abs=1e-8)
    assert res_l.trades[0]["reason"] == "liquidation"
    assert res_l.trades[0]["liquidated"] is True
    assert res_l.trades[0]["exit_price"] == pytest.approx(expected_long_liq, abs=1e-8)
    assert sum(t["pnl"] for t in res_l.trades) == pytest.approx(
        res_l.metrics["final_equity"] - cfg.initial_capital, abs=1e-8
    )

    # 2) Leveraged Short liquidation: bar 2 high = 109.50 >= 109.45273...
    df_short = _make_bars(
        [
            (100.0, 100.5, 99.5, 100.0),
            (100.0, 105.0, 99.0, 104.0),  # safe (105 < 109.452)
            (104.0, 109.50, 103.5, 108.0),
        ]
    )
    res_s = run_backtest(df_short, SequenceStrategy([-1, -1, -1]), cfg)
    assert len(res_s.liquidation_events) == 1
    liq_s = res_s.liquidation_events[0]
    expected_short_liq = 100.0 * 1.10 / 1.005
    assert liq_s.liq_price == pytest.approx(expected_short_liq, abs=1e-8)
    assert res_s.trades[0]["reason"] == "liquidation"
    assert res_s.trades[0]["exit_price"] == pytest.approx(expected_short_liq, abs=1e-8)
    assert sum(t["pnl"] for t in res_s.trades) == pytest.approx(
        res_s.metrics["final_equity"] - cfg.initial_capital, abs=1e-8
    )


def test_funding_charged_at_8h_intervals_and_reconciles() -> None:
    """Verify 8h funding settles only on bars already held entering the funding boundary.

    - Bar 0 (00:00): signal +1 (flat at 00:00 -> NO funding applied at bar 0).
    - Bar 1 (01:00): enters long 100 units @ open 100.0 (notional = 10,000).
    - Bar 2 (02:00): is_funding_bar=True, rate=+0.001 (0.10%), open=100.0 -> Long pays 10.0!
    - Bar 3 (03:00): is_funding_bar=True, rate=-0.0005 (-0.05%), open=100.0 -> Long receives 5.0!
    - Net funding_paid = 10.0 - 5.0 = +5.0; price unchanged -> net_pnl = -5.0.
    """
    df = _make_bars(
        [
            (100.0, 100.0, 100.0, 100.0),
            (100.0, 100.0, 100.0, 100.0),
            (100.0, 100.0, 100.0, 100.0),
            (100.0, 100.0, 100.0, 100.0),
        ],
        funding_bars={0: 0.01, 2: 0.001, 3: -0.0005},
    )
    cfg = EngineConfig(
        initial_capital=10_000.0,
        maker_fee_bps=0.0,
        taker_fee_bps=0.0,
        base_slippage_bps=0.0,
        vol_slippage_mult=0.0,
        stop_loss_pct=None,
        take_profit_pct=None,
    )
    res = run_backtest(df, SequenceStrategy([1, 1, 1, 1]), cfg)
    assert len(res.funding_events) == 2  # Bar 0 skipped because flat entering bar 0
    assert res.trades[0]["funding_paid"] == pytest.approx(5.0, abs=1e-8)
    assert res.trades[0]["pnl"] == pytest.approx(-5.0, abs=1e-8)
    assert res.metrics["final_equity"] == pytest.approx(9_995.0, abs=1e-8)


def test_determinism_and_all_builtin_strategies() -> None:
    """Identical inputs & seed yield identical runs across all 4 built-in strategies."""
    from app.data.loader import MarketDataLoader

    loaded = MarketDataLoader().load_dataset("BTCUSDT", "1h")
    df = loaded.merged.iloc[:800].reset_index(drop=True)
    cfg = EngineConfig(leverage=2.0)

    for StratCls in (
        SmaEmaCrossoverStrategy,
        RsiMeanReversionStrategy,
        DonchianBreakoutStrategy,
        FundingContrarianStrategy,
    ):
        r1 = run_backtest(df, StratCls(), cfg, timeframe="1h")
        r2 = run_backtest(df, StratCls(), cfg, timeframe="1h")
        assert r1.metrics["final_equity"] == r2.metrics["final_equity"]
        assert r1.trades == r2.trades
        assert r1.equity_curve == r2.equity_curve
        assert sum(t["pnl"] for t in r1.trades) == pytest.approx(
            r1.metrics["final_equity"] - cfg.initial_capital, abs=1e-6
        )


def test_hand_computed_metrics_and_kill_switch() -> None:
    """Verify hand-computed metrics (Sharpe, DD, DD duration, Profit Factor, Benchmark) and DD kill-switch.

    Hand-computed sequence:
    - Bars 0..4 (1h each): equity = [10000, 11000, 9900, 9900, 12000]
      Returns r = [+0.10, -0.10, 0.0, +2100/9900]
      Peak=11000 at bar 1, trough=9900 at bars 2 & 3 -> max_dd = (11000-9900)/11000 = 0.10
      Recover to 12000 at bar 4 -> max_dd_duration_bars = 2 (bars 2..3 before bar 4 new peak: 3-1=2)
      wait: at bar 2 (9900 < 11000) bars=1; at bar 3 (9900 < 11000) bars=2; at bar 4 (12000 >= 12000) new peak!
      So max_drawdown_duration_bars = 2, max_drawdown_duration_hours = 2.0.
    """
    import math
    import numpy as np
    from app.engine.metrics import compute_metrics

    df = _make_bars(
        [
            (100, 100, 100, 100),
            (110, 110, 110, 110),
            (99, 99, 99, 99),
            (99, 99, 99, 99),
            (120, 120, 120, 120),
        ]
    )
    eq_curve = [
        {"ts": df.loc[i, "ts"], "equity": val}
        for i, val in enumerate([10_000.0, 11_000.0, 9_900.0, 9_900.0, 12_000.0])
    ]
    trades = [
        {"pnl": 1000.0, "fees": 5.0, "funding_paid": 0.0, "qty": 10.0, "entry_price": 100.0, "exit_price": 110.0, "holding_bars": 1},
        {"pnl": -1100.0, "fees": 5.0, "funding_paid": 0.0, "qty": 10.0, "entry_price": 110.0, "exit_price": 99.0, "holding_bars": 1},
        {"pnl": 2100.0, "fees": 5.0, "funding_paid": 0.0, "qty": 10.0, "entry_price": 99.0, "exit_price": 120.0, "holding_bars": 1},
    ]
    m = compute_metrics(eq_curve, trades, df, timeframe="1h", initial_capital=10_000.0)
    rets = np.array([0.10, -0.10, 0.0, 2100.0 / 9900.0])
    exp_sharpe = float(rets.mean() / np.std(rets, ddof=1) * math.sqrt(8760.0))

    assert m["total_return"] == pytest.approx(0.20, abs=1e-9)
    assert m["max_drawdown"] == pytest.approx(0.10, abs=1e-9)
    assert m["max_drawdown_duration_bars"] == 2
    assert m["max_drawdown_duration_hours"] == pytest.approx(2.0)
    assert m["profit_factor"] == pytest.approx(3100.0 / 1100.0, abs=1e-9)
    assert m["win_rate"] == pytest.approx(2.0 / 3.0, abs=1e-9)
    assert m["avg_win"] == pytest.approx(1550.0, abs=1e-9)
    assert m["avg_loss"] == pytest.approx(-1100.0, abs=1e-9)
    assert m["sharpe"] == pytest.approx(exp_sharpe, abs=1e-9)
    assert m["benchmark_return"] == pytest.approx(0.20, abs=1e-9)

    # Max drawdown kill-switch halts trading once DD >= 10%
    df_ks = _make_bars(
        [
            (100, 100, 100, 100),  # sig +1
            (100, 100, 85, 85),    # fill @ 100, close @ 85 -> DD=15% triggers kill_switch
            (85, 90, 80, 90),      # exits at open 85 due to kill_switch
            (90, 95, 89, 95),      # sig +1 ignored because halted_by_kill_switch=True
        ]
    )
    cfg_ks = EngineConfig(
        initial_capital=10_000.0,
        maker_fee_bps=0.0,
        taker_fee_bps=0.0,
        base_slippage_bps=0.0,
        vol_slippage_mult=0.0,
        stop_loss_pct=None,
        take_profit_pct=None,
        max_drawdown_kill_switch=0.10,
    )
    res_ks = run_backtest(df_ks, SequenceStrategy([1, 1, 1, 1]), cfg_ks)
    assert res_ks.halted_by_kill_switch is True
    assert len(res_ks.trades) == 1
    assert res_ks.trades[0]["reason"] == "kill_switch"

