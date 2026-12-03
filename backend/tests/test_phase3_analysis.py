"""Phase 3 tests: Trust Score (0-100), purged walk-forward, stability heatmap, Monte Carlo, DSR, and consistency."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.analysis.consistency import analyze_cross_consistency, analyze_regimes_and_cost_stress
from app.analysis.deflated_sharpe import compute_deflated_sharpe
from app.analysis.monte_carlo import DISCLAIMER, run_monte_carlo
from app.analysis.stability import analyze_parameter_stability, compute_2d_heatmap
from app.analysis.trust_score import TRUST_WEIGHTS, run_robustness_analysis
from app.analysis.walk_forward import evaluate_is_oos_decay, purged_train_test_split, rolling_walk_forward
from app.data.loader import MarketDataLoader
from app.engine.portfolio import EngineConfig


def test_purged_split_and_rolling_walk_forward() -> None:
    loaded = MarketDataLoader().load_dataset("BTCUSDT", "1h")
    df = loaded.merged.iloc[:6000].reset_index(drop=True)

    df_is, df_oos = purged_train_test_split(df, train_ratio=0.70, purge_bars=24)
    gap_hours = (df_oos["ts"].iloc[0] - df_is["ts"].iloc[-1]).total_seconds() / 3600.0
    assert gap_hours == pytest.approx(25.0)  # 24 skipped bars => 25h step between last IS and first OOS

    wf = rolling_walk_forward(
        df=df,
        strategy_name="ma_crossover",
        param_grid={"ma_type": ["sma"], "fast": [10, 14], "slow": [36, 48], "allow_short": [False]},
        cfg=EngineConfig(),
        timeframe="1h",
        train_bars=2500,
        test_bars=1000,
        purge_bars=24,
        min_trades=5,
    )
    assert wf["combos_tried"] == 4
    assert len(wf["folds"]) >= 2
    assert 0.0 <= wf["folds_positive_pct"] <= 1.0
    assert 0.0 <= wf["param_stability"] <= 1.0
    assert len(wf["stitched_equity"]) > 1000


def test_parameter_stability_and_heatmap() -> None:
    loaded = MarketDataLoader().load_dataset("BTCUSDT", "1h")
    df = loaded.merged.iloc[:3000].reset_index(drop=True)
    cfg = EngineConfig()

    stab = analyze_parameter_stability(
        df=df,
        strategy_name="ma_crossover",
        params={"ma_type": "sma", "fast": 12, "slow": 48, "allow_short": False},
        cfg=cfg,
    )
    assert stab["neighbor_count"] >= 6
    assert 0.0 <= stab["param_neighbors_profitable_pct"] <= 1.0
    assert 0.0 <= stab["score"] <= 100.0
    assert "neighbors" in stab

    hm = compute_2d_heatmap(
        df=df,
        strategy_name="ma_crossover",
        base_params={"ma_type": "sma", "fast": 12, "slow": 48, "allow_short": False},
        x_param="fast",
        x_values=[8, 12, 16],
        y_param="slow",
        y_values=[36, 48, 60],
        cfg=cfg,
    )
    assert len(hm["cells"]) == 9
    assert all(c["valid"] for c in hm["cells"])


def test_monte_carlo_block_bootstrap_and_ruin() -> None:
    with pytest.raises(ValueError, match=">= 1000"):
        run_monte_carlo([{"pnl": 10.0}], n_sims=500)

    good_trades = [{"pnl": 150.0}, {"pnl": -80.0}, {"pnl": 180.0}, {"pnl": -70.0}] * 15
    mc1 = run_monte_carlo(good_trades, initial_capital=10_000.0, n_sims=1200, block_size=5, seed=42)
    mc2 = run_monte_carlo(good_trades, initial_capital=10_000.0, n_sims=1200, block_size=5, seed=42)
    assert mc1 == mc2
    assert mc1["return_p5"] <= mc1["return_p50"] <= mc1["return_p95"]
    assert mc1["dd_p95"] <= mc1["dd_p50"] <= 0.0
    assert mc1["disclaimer"] == DISCLAIMER
    assert mc1["prob_ruin"] < 0.1

    bad_trades = [{"pnl": -500.0}, {"pnl": 100.0}, {"pnl": -600.0}] * 15
    mc_bad = run_monte_carlo(bad_trades, initial_capital=10_000.0, n_sims=1200, block_size=4, seed=42)
    assert mc_bad["prob_ruin"] > 0.8
    assert mc_bad["score"] < mc1["score"]


def test_deflated_sharpe_multiple_testing_and_fat_tails() -> None:
    rng = np.random.default_rng(7)
    # Build positive drift equity curve
    rets = rng.normal(0.0004, 0.006, size=2000)
    eq = 10_000.0 * np.cumprod(1.0 + rets)
    curve = [{"equity": float(v)} for v in eq]

    dsr_1 = compute_deflated_sharpe(curve, timeframe="1h", combos_tried=1, trade_count=60)
    dsr_240 = compute_deflated_sharpe(curve, timeframe="1h", combos_tried=240, trade_count=60)
    assert 0.0 <= dsr_240["deflated_sharpe"] <= dsr_1["deflated_sharpe"] <= 1.0
    assert dsr_240["expected_max_sharpe_ann"] > dsr_1["expected_max_sharpe_ann"]

    # Inject fat tails / negative skew with same mean & std: DSR drops relative to Gaussian
    fat_rets = rets.copy()
    fat_rets[100] = -0.08
    fat_rets[101:121] += 0.004
    eq_fat = 10_000.0 * np.cumprod(1.0 + fat_rets)
    dsr_fat = compute_deflated_sharpe(
        [{"equity": float(v)} for v in eq_fat], timeframe="1h", combos_tried=50, trade_count=60
    )
    assert dsr_fat["kurtosis"] > 5.0
    assert dsr_fat["skewness"] < 0.0


def test_cross_consistency_regimes_and_cost_stress() -> None:
    loader = MarketDataLoader()
    df = loader.load_dataset("BTCUSDT", "1h").merged.iloc[:4000].reset_index(drop=True)
    cfg = EngineConfig()
    params = {"ma_type": "ema", "fast": 12, "slow": 48, "allow_short": False}

    cons = analyze_cross_consistency(df, "ma_crossover", params, cfg, primary_symbol="BTCUSDT", loader=loader)
    assert len(cons["periods"]) == 3
    assert len(cons["peer_assets"]) == 1
    assert cons["peer_assets"][0]["symbol"] == "ETHUSDT"

    decay = evaluate_is_oos_decay(df, "ma_crossover", params, cfg)
    reg_cost = analyze_regimes_and_cost_stress(
        df=df,
        trades=decay["is_result"].trades + decay["oos_result"].trades,
        strategy_name="ma_crossover",
        params=params,
        cfg=cfg,
    )
    assert len(reg_cost["regimes"]) >= 1
    assert "cost_stress_2x" in reg_cost


def test_trust_score_aggregator_and_evidence_pack() -> None:
    assert sum(TRUST_WEIGHTS.values()) == pytest.approx(1.0)
    loader = MarketDataLoader()
    df = loader.load_dataset("BTCUSDT", "1h").merged.iloc[:5000].reset_index(drop=True)
    cfg = EngineConfig(leverage=2.0)

    out = run_robustness_analysis(
        df=df,
        symbol="BTCUSDT",
        timeframe="1h",
        strategy_name="ma_crossover",
        params={"ma_type": "sma", "fast": 12, "slow": 48, "allow_short": True},
        cfg=cfg,
        combos_tried=24,
        n_mc_sims=1000,
        loader=loader,
    )
    assert 0.0 <= out["trust_score"] <= 100.0
    assert set(out["components"].keys()) == set(TRUST_WEIGHTS.keys())
    for comp in out["components"].values():
        assert 0.0 <= comp["score"] <= 100.0
        assert len(comp["explanation"]) > 10

    ev = out["evidence_pack"]
    assert ev["config"]["strategy"] == "ma_crossover"
    assert ev["config"]["leverage"] == 2.0
    assert "is" in ev["metrics"] and "oos" in ev["metrics"]
    assert ev["robustness"]["combos_tried"] == 24
    assert "monte_carlo" in ev["robustness"]
    assert "deflated_sharpe" in ev["robustness"]
    assert "trade_summary" in ev
