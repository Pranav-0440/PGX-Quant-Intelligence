# PGX Quant Intelligence — Critic Evaluation Report

Generated: `2026-12-07 18:05:36 UTC` | Failure Gallery Cases: `8` | Monte Carlo Sims/Case: `1000`

> **Offline Mock Mode Notice (`MOCK_LLM=1`)**: Evaluated using `MockLLMClient` (`mock-deterministic-critic-v2`), which derives all verdicts, weaknesses, and citations deterministically from quantitative evidence packs without billing live LLM tokens. Billed API tokens report `0`; estimated prompt context budgets are reported separately for 1x (`single`) vs ~3.2x (`debate`) comparison. Swap `ANTHROPIC_API_KEY` + `MOCK_LLM=0` to benchmark live Claude runs.

## 1. Mode Comparison Summary (`single` vs. `debate`)

| Mode | Provider / Model | Aligned Verdict Accuracy | Raw Verdict Match | Critic Claims Verified | Debate Claims Verified | Schema Failures / Retries | LLM Calls | Avg LLM Latency (ms) | Billed Tokens (In/Out) | Est. Prompt Context Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `single` | `mock` / `mock-deterministic-critic-v2` | 7/8 (87.5%) | 6/8 (75.0%) | 77/77 (100.0%) | n/a | 0 / 0 (0.0%) | 8 | 0.05 | 0 / 0 (`mock`) | ~5748 |
| `debate` | `mock` / `mock-deterministic-critic-v2` | 7/8 (87.5%) | 6/8 (75.0%) | 77/77 (100.0%) | 96/96 (100.0%) | 0 / 0 (0.0%) | 24 | 0.07 | 0 / 0 (`mock`) | ~18401 |

*Taxonomy alignment note*: `CriticReport.verdict` restricts predictions to `{robust, fragile, likely_overfit, insufficient_evidence}`. In aligned evaluation, the Failure Gallery `regime_dependent` class is counted correct only when `verdict == "fragile"` **and** at least one cited weakness explicitly identifies regime PnL concentration. Strict unmapped matches are shown in **Raw Verdict Match** and the confusion matrices below.

## 2. Detailed Results — `single` Mode

### Confusion Matrix

| Ground Truth \ Predicted | `robust` | `fragile` | `likely_overfit` | `insufficient_evidence` |
| --- | ---: | ---: | ---: | ---: |
| `robust` | 1 | 0 | 0 | 1 |
| `fragile` | 0 | 3 | 0 | 0 |
| `likely_overfit` | 0 | 0 | 2 | 0 |
| `regime_dependent` | 0 | 1 | 0 | 0 |

### Per-Case Quantitative & Critic Breakdown

| Case ID | Asset | Strategy | Trust Score | Full / IS / OOS Sharpe | OOS Trades | 2x Cost Sharpe | Liqs | Ground Truth | Predicted | Aligned Match | Claims Verified |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- | :---: | ---: |
| `overfit_btc_don_headline` | BTCUSDT | `donchian_breakout` | 38.4 | 0.44 / 0.91 / -0.63 | 12 | 0.16 | 0 | `likely_overfit` | `likely_overfit` | PASS | 9/9 |
| `overfit_eth_ema` | ETHUSDT | `ma_crossover` | 4.0 | -0.17 / 0.80 / -3.19 | 28 | -0.60 | 0 | `likely_overfit` | `likely_overfit` | PASS | 15/15 |
| `fragile_cost_btc_don` | BTCUSDT | `donchian_breakout` | 45.4 | 0.35 / 0.51 / 0.30 | 15 | -0.32 | 0 | `fragile` | `fragile` | PASS | 6/6 |
| `fragile_cost_btc_funding` | BTCUSDT | `funding_contrarian` | 46.7 | 0.34 / 0.15 / 1.01 | 35 | -0.19 | 0 | `fragile` | `fragile` | PASS | 9/9 |
| `fragile_leverage_btc_10x` | BTCUSDT | `ma_crossover` | 24.7 | -0.79 / -1.06 / 0.48 | 19 | -1.07 | 2 | `fragile` | `fragile` | PASS | 11/11 |
| `regime_eth_don_highvol` | ETHUSDT | `donchian_breakout` | 44.8 | 0.56 / 0.00 / 2.10 | 12 | 0.11 | 0 | `regime_dependent` | `fragile` | PASS | 11/11 |
| `robust_eth_don_36_18` | ETHUSDT | `donchian_breakout` | 55.9 | 0.67 / 0.44 / 1.50 | 11 | 0.21 | 0 | `robust` | `robust` | PASS | 9/9 |
| `robust_eth_don_44_22` | ETHUSDT | `donchian_breakout` | 67.0 | 2.10 / 2.47 / 1.17 | 8 | 1.79 | 0 | `robust` | `insufficient_evidence` | MISS | 7/7 |

### Misses & Unverifiable Claims

- **`robust_eth_don_44_22`** (ground truth `robust`, predicted `insufficient_evidence`, Trust Score `67.0`, OOS trades `8`): Expected verdict='robust', got 'insufficient_evidence' (Low trade count (full=38, oos=8) limits statistical power.).
- Unverifiable / hallucinated evidence claims: **0**.

## 2. Detailed Results — `debate` Mode

### Confusion Matrix

| Ground Truth \ Predicted | `robust` | `fragile` | `likely_overfit` | `insufficient_evidence` |
| --- | ---: | ---: | ---: | ---: |
| `robust` | 1 | 0 | 0 | 1 |
| `fragile` | 0 | 3 | 0 | 0 |
| `likely_overfit` | 0 | 0 | 2 | 0 |
| `regime_dependent` | 0 | 1 | 0 | 0 |

### Per-Case Quantitative & Critic Breakdown

| Case ID | Asset | Strategy | Trust Score | Full / IS / OOS Sharpe | OOS Trades | 2x Cost Sharpe | Liqs | Ground Truth | Predicted | Aligned Match | Claims Verified |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- | :---: | ---: |
| `overfit_btc_don_headline` | BTCUSDT | `donchian_breakout` | 38.4 | 0.44 / 0.91 / -0.63 | 12 | 0.16 | 0 | `likely_overfit` | `likely_overfit` | PASS | 9/9 |
| `overfit_eth_ema` | ETHUSDT | `ma_crossover` | 4.0 | -0.17 / 0.80 / -3.19 | 28 | -0.60 | 0 | `likely_overfit` | `likely_overfit` | PASS | 15/15 |
| `fragile_cost_btc_don` | BTCUSDT | `donchian_breakout` | 45.4 | 0.35 / 0.51 / 0.30 | 15 | -0.32 | 0 | `fragile` | `fragile` | PASS | 6/6 |
| `fragile_cost_btc_funding` | BTCUSDT | `funding_contrarian` | 46.7 | 0.34 / 0.15 / 1.01 | 35 | -0.19 | 0 | `fragile` | `fragile` | PASS | 9/9 |
| `fragile_leverage_btc_10x` | BTCUSDT | `ma_crossover` | 24.7 | -0.79 / -1.06 / 0.48 | 19 | -1.07 | 2 | `fragile` | `fragile` | PASS | 11/11 |
| `regime_eth_don_highvol` | ETHUSDT | `donchian_breakout` | 44.8 | 0.56 / 0.00 / 2.10 | 12 | 0.11 | 0 | `regime_dependent` | `fragile` | PASS | 11/11 |
| `robust_eth_don_36_18` | ETHUSDT | `donchian_breakout` | 55.9 | 0.67 / 0.44 / 1.50 | 11 | 0.21 | 0 | `robust` | `robust` | PASS | 9/9 |
| `robust_eth_don_44_22` | ETHUSDT | `donchian_breakout` | 67.0 | 2.10 / 2.47 / 1.17 | 8 | 1.79 | 0 | `robust` | `insufficient_evidence` | MISS | 7/7 |

### Misses & Unverifiable Claims

- **`robust_eth_don_44_22`** (ground truth `robust`, predicted `insufficient_evidence`, Trust Score `67.0`, OOS trades `8`): Expected verdict='robust', got 'insufficient_evidence' (Low trade count (full=38, oos=8) limits statistical power.).
- Unverifiable / hallucinated evidence claims: **0**.

## 3. Single vs. Debate Disagreements

- No verdict disagreements between `single` and `debate` modes on the current Failure Gallery set.

## 4. Reproducibility

```bash
cd backend
MOCK_LLM=1 python -m app.evaluation.run --mode both --out docs/critic_evaluation.md
```
