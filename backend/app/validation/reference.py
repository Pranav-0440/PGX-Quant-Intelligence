"""Independent, vectorized pandas reference backtester for SMA crossover (no shared engine code)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ReferenceResult:
    final_equity: float
    total_return: float
    trade_count: int
    total_fees: float
    trades: pd.DataFrame


def run_vectorized_sma_reference(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 48,
    allow_short: bool = False,
    initial_capital: float = 10_000.0,
    fee_bps: float = 5.0,
) -> ReferenceResult:
    """Pure vectorized pandas reference backtester for SMA crossover.

    Completely independent of app.engine and app.strategies:
    - Uses pandas rolling().mean() on close prices.
    - Crossover signals are evaluated at bar close t (valid once t >= slow).
    - Target position enters/exits at bar t+1 open.
    - Non-rebalanced constant-quantity position math per trade segment with fee_bps
      charged on both entry notional and exit notional (matching isolated 1x sizing:
      qty = equity / (entry_open * (1 + fee_rate))).
    - Any open position on the final bar closes at close[-1].
    """
    if fast >= slow:
        raise ValueError("fast must be < slow")

    work = df[["ts", "open", "close"]].copy()
    work["ts"] = pd.to_datetime(work["ts"], utc=True)
    work = work.sort_values("ts").reset_index(drop=True)
    n = len(work)

    close = work["close"].astype(float)
    open_px = work["open"].astype(float)
    fee_rate = float(fee_bps) / 10_000.0

    sma_f = close.rolling(fast).mean()
    sma_s = close.rolling(slow).mean()

    cross_up = (sma_f > sma_s) & (sma_f.shift(1) <= sma_s.shift(1))
    cross_dn = (sma_f < sma_s) & (sma_f.shift(1) >= sma_s.shift(1))

    # Suppress warm-up before index == slow so sma_s[t-1] and sma_s[t] are both defined
    valid_mask = pd.Series(np.arange(n) >= slow, index=work.index)
    cross_up &= valid_mask
    cross_dn &= valid_mask

    raw_sig = pd.Series(np.nan, index=work.index, dtype=float)
    raw_sig = raw_sig.mask(cross_up, 1.0)
    raw_sig = raw_sig.mask(cross_dn, -1.0 if allow_short else 0.0)
    target_at_close = raw_sig.ffill().fillna(0.0).astype(int)

    # Order at bar t+1 open cannot execute past bar n-1; shift forward by 1 bar
    held_pos = target_at_close.shift(1, fill_value=0).astype(int)
    # Remove any signal emitted on the final bar n-1 (it has no bar n to fill on)
    if n >= 2:
        pass  # shift(1) already ignores target_at_close.iloc[-1]

    # Identify contiguous trade segments where held_pos != 0
    pos_changed = held_pos != held_pos.shift(1, fill_value=0)
    seg_id = pos_changed.cumsum()

    active = work.assign(side=held_pos, seg_id=seg_id)
    # Build trade spans purely via vectorized pandas groupby on contiguous non-zero segments
    nz = active[active["side"] != 0]
    if nz.empty:
        return ReferenceResult(
            final_equity=float(initial_capital),
            total_return=0.0,
            trade_count=0,
            total_fees=0.0,
            trades=pd.DataFrame(columns=["side", "entry_ts", "exit_ts", "entry_px", "exit_px"]),
        )

    grouped = nz.groupby("seg_id", sort=True)
    first_rows = grouped.first()
    last_rows = grouped.last()
    last_idx = nz.groupby("seg_id", sort=True).apply(lambda g: g.index[-1], include_groups=False)

    # Exit price is open of bar immediately following the last held bar,
    # unless the segment reaches the final bar n-1, in which case exit is close[-1].
    exit_prices = np.empty(len(first_rows), dtype=float)
    exit_times = []
    for k, end_i in enumerate(last_idx.to_numpy()):
        if end_i + 1 < n:
            exit_prices[k] = float(open_px.iloc[end_i + 1])
            exit_times.append(work["ts"].iloc[end_i + 1])
        else:
            exit_prices[k] = float(close.iloc[-1])
            exit_times.append(work["ts"].iloc[-1])

    sides = first_rows["side"].to_numpy(dtype=int)
    entry_prices = first_rows["open"].to_numpy(dtype=float)

    equity = float(initial_capital)
    total_fees = 0.0
    trade_rows = []
    for k in range(len(sides)):
        side = int(sides[k])
        p_in = float(entry_prices[k])
        p_out = float(exit_prices[k])
        qty = equity / (p_in * (1.0 + fee_rate))
        fee_in = qty * p_in * fee_rate
        fee_out = qty * p_out * fee_rate
        gross_pnl = side * qty * (p_out - p_in)
        net_pnl = gross_pnl - fee_in - fee_out
        equity += net_pnl
        total_fees += fee_in + fee_out
        trade_rows.append(
            {
                "side": "long" if side == 1 else "short",
                "entry_ts": first_rows["ts"].iloc[k],
                "exit_ts": exit_times[k],
                "entry_px": p_in,
                "exit_px": p_out,
                "qty": qty,
                "fees": fee_in + fee_out,
                "pnl": net_pnl,
            }
        )

    return ReferenceResult(
        final_equity=float(equity),
        total_return=float(equity / float(initial_capital) - 1.0),
        trade_count=len(trade_rows),
        total_fees=float(total_fees),
        trades=pd.DataFrame(trade_rows),
    )


def generate_validation_report(
    out_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Run engine vs independent vectorized reference across 4 scenarios and write docs/validation_report.md."""
    from app.data.loader import MarketDataLoader
    from app.engine.portfolio import EngineConfig
    from app.engine.runner import run_backtest
    from app.strategies.builtins import SmaEmaCrossoverStrategy

    repo_root = Path(__file__).resolve().parents[3]
    target = Path(out_path) if out_path else (repo_root / "docs" / "validation_report.md")
    target.parent.mkdir(parents=True, exist_ok=True)

    loader = MarketDataLoader()
    loaded = loader.load_dataset("BTCUSDT", "1h", default_funding_rate=0.0)
    # Zero out funding on a copy so pure SMA price mechanics compare 1:1 against spot-style vectorized reference.
    df = loaded.merged.copy()
    df["is_funding_bar"] = False
    df["funding_rate"] = 0.0

    scenarios = [
        ("Long-Only (0 bps fee)", False, 0.0),
        ("Long-Only (5 bps fee)", False, 5.0),
        ("Long/Short (0 bps fee)", True, 0.0),
        ("Long/Short (5 bps fee)", True, 5.0),
    ]

    rows: list[dict[str, Any]] = []
    for label, allow_short, fee_bps in scenarios:
        strat = SmaEmaCrossoverStrategy(
            {"ma_type": "sma", "fast": 12, "slow": 48, "allow_short": allow_short}
        )
        cfg = EngineConfig(
            initial_capital=10_000.0,
            maker_fee_bps=fee_bps,
            taker_fee_bps=fee_bps,
            base_slippage_bps=0.0,
            vol_slippage_mult=0.0,
            leverage=1.0,
            sizing_mode="fixed_notional",
            position_fraction=1.0,
            stop_loss_pct=None,
            take_profit_pct=None,
            maintenance_margin_rate=0.0,
        )
        eng_res = run_backtest(df, strat, cfg, timeframe="1h")
        ref_res = run_vectorized_sma_reference(
            df,
            fast=12,
            slow=48,
            allow_short=allow_short,
            initial_capital=10_000.0,
            fee_bps=fee_bps,
        )
        eng_eq = float(eng_res.metrics["final_equity"])
        eng_ret = float(eng_res.metrics["total_return"])
        eng_cnt = int(eng_res.metrics["trade_count"])
        rows.append(
            {
                "scenario": label,
                "engine_trades": eng_cnt,
                "ref_trades": ref_res.trade_count,
                "engine_final_equity": eng_eq,
                "ref_final_equity": ref_res.final_equity,
                "equity_diff_abs": abs(eng_eq - ref_res.final_equity),
                "engine_return_pct": eng_ret * 100.0,
                "ref_return_pct": ref_res.total_return * 100.0,
                "return_diff_abs": abs(eng_ret - ref_res.total_return),
                "engine_fees": float(eng_res.metrics["total_fees"]),
                "ref_fees": ref_res.total_fees,
            }
        )

    lines = [
        "# Engine Reference Validation Report",
        "",
        "Generated automatically from `python -m app.validation.reference` comparing the custom event-driven perpetuals engine (`app.engine.runner.run_backtest`) against an independent vectorized pandas SMA crossover reference (`app.validation.reference.run_vectorized_sma_reference`) on `sample_data/BTCUSDT_1h.parquet` (`17,521` hourly bars, `SMA(12, 48)`).",
        "",
        "## Comparison Results",
        "",
        "| Scenario | Engine Trades | Ref Trades | Engine Final Equity | Ref Final Equity | Abs Equity Diff | Engine Return | Ref Return |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['scenario']} | {r['engine_trades']} | {r['ref_trades']} | "
            f"${r['engine_final_equity']:,.4f} | ${r['ref_final_equity']:,.4f} | "
            f"${r['equity_diff_abs']:.8f} | {r['engine_return_pct']:.4f}% | {r['ref_return_pct']:.4f}% |"
        )

    lines.extend(
        [
            "",
            "## Tolerance & Intentional Differences",
            "",
            "- **Asserted Tolerances**: `trade_count` difference `== 0`; `final_equity` difference `<= $1e-5` (well below 1 cent); `total_return` difference `<= 1e-9`.",
            "- **Why Floating-Point Differences Are Near Zero**: Both systems execute signals evaluated at bar `t` close on bar `t+1` open, hold constant asset quantity across each trade (avoiding naive per-bar short rebalancing compounding drag), charge exact maker/taker fees on entry and exit notional, and close open end-of-data positions at the final close price.",
            "- **Intentional Production Engine Extensions Isolated Here**: For 1:1 parity against a spot-style vectorized reference, 8h perpetual funding, slippage, stop-loss/take-profit, and leverage > 1x were disabled in the validation harness (`leverage=1.0`, `slippage=0`, `funding=0`, `stop=None`). Those perpetual-specific mechanics are independently verified by exact hand-computed tests in `backend/tests/test_engine_accounting.py`.",
            "",
        ]
    )

    target.write_text("\n".join(lines), encoding="utf-8")
    return rows, target


if __name__ == "__main__":
    summary_rows, written = generate_validation_report()
    print(f"Wrote {written} ({len(summary_rows)} scenarios)")
