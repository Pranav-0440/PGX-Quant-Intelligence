# Engine Reference Validation Report

Generated automatically from `python -m app.validation.reference` comparing the custom event-driven perpetuals engine (`app.engine.runner.run_backtest`) against an independent vectorized pandas SMA crossover reference (`app.validation.reference.run_vectorized_sma_reference`) on `sample_data/BTCUSDT_1h.parquet` (`17,521` hourly bars, `SMA(12, 48)`).

## Comparison Results

| Scenario | Engine Trades | Ref Trades | Engine Final Equity | Ref Final Equity | Abs Equity Diff | Engine Return | Ref Return |
|---|---:|---:|---:|---:|---:|---:|---:|
| Long-Only (0 bps fee) | 225 | 225 | $10,228.4072 | $10,228.4072 | $0.00000000 | 2.2841% | 2.2841% |
| Long-Only (5 bps fee) | 225 | 225 | $8,167.5489 | $8,167.5489 | $0.00000000 | -18.3245% | -18.3245% |
| Long/Short (0 bps fee) | 449 | 449 | $7,857.7468 | $7,857.7468 | $0.00000000 | -21.4225% | -21.4225% |
| Long/Short (5 bps fee) | 449 | 449 | $5,013.6076 | $5,013.6076 | $0.00000000 | -49.8639% | -49.8639% |

## Tolerance & Intentional Differences

- **Asserted Tolerances**: `trade_count` difference `== 0`; `final_equity` difference `<= $1e-5` (well below 1 cent); `total_return` difference `<= 1e-9`.
- **Why Floating-Point Differences Are Near Zero**: Both systems execute signals evaluated at bar `t` close on bar `t+1` open, hold constant asset quantity across each trade (avoiding naive per-bar short rebalancing compounding drag), charge exact maker/taker fees on entry and exit notional, and close open end-of-data positions at the final close price.
- **Intentional Production Engine Extensions Isolated Here**: For 1:1 parity against a spot-style vectorized reference, 8h perpetual funding, slippage, stop-loss/take-profit, and leverage > 1x were disabled in the validation harness (`leverage=1.0`, `slippage=0`, `funding=0`, `stop=None`). Those perpetual-specific mechanics are independently verified by exact hand-computed tests in `backend/tests/test_engine_accounting.py`.
