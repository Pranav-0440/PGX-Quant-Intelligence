"""Phase 1 credibility tests: event-driven engine vs independent vectorized pandas reference."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.data.loader import MarketDataLoader
from app.engine.portfolio import EngineConfig
from app.engine.runner import run_backtest
from app.strategies.builtins import SmaEmaCrossoverStrategy
from app.validation.reference import generate_validation_report, run_vectorized_sma_reference


@pytest.mark.parametrize(
    ("allow_short", "fee_bps"),
    [
        (False, 0.0),
        (False, 5.0),
        (True, 0.0),
        (True, 5.0),
    ],
)
def test_engine_matches_independent_vectorized_sma_reference(
    allow_short: bool, fee_bps: float
) -> None:
    """Verify exact parity on BTCUSDT 1h sample dataset with zero and non-zero fees.

    Documented tolerances:
    - trade_count: exact integer equality (0 difference)
    - final_equity: <= 1e-5 USD (IEEE-754 floating point accumulation across ~300 trades)
    - total_return: <= 1e-9
    """
    loader = MarketDataLoader()
    loaded = loader.load_dataset("BTCUSDT", "1h", default_funding_rate=0.0)
    df = loaded.merged.copy()
    # Isolate pure price + fee mechanics for parity check against spot-style vectorized reference.
    df["is_funding_bar"] = False
    df["funding_rate"] = 0.0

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

    assert eng_res.metrics["trade_count"] == ref_res.trade_count
    assert abs(eng_res.metrics["final_equity"] - ref_res.final_equity) <= 1e-5
    assert abs(eng_res.metrics["total_return"] - ref_res.total_return) <= 1e-9
    assert abs(eng_res.metrics["total_fees"] - ref_res.total_fees) <= 1e-5


def test_generate_validation_report_writes_markdown(tmp_path: Path) -> None:
    out_file = tmp_path / "validation_report.md"
    rows, path = generate_validation_report(out_file)
    assert path.exists()
    assert len(rows) == 4
    text = path.read_text(encoding="utf-8")
    assert "Long-Only (0 bps fee)" in text
    assert "Long/Short (5 bps fee)" in text
