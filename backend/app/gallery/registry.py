"""Seeded Failure Gallery of 8 empirically calibrated strategy cases on bundled Binance futures data."""

from __future__ import annotations

from app.gallery.schemas import GalleryCase

GALLERY_CASES: list[GalleryCase] = [
    GalleryCase(
        case_id="overfit_btc_don_headline",
        title="Overfit Grid-Searched Breakout (Headline Demo)",
        archetype="high_is_oos_collapse_multiple_testing",
        ground_truth_verdict="likely_overfit",
        headline=True,
        symbol="BTCUSDT",
        timeframe="1h",
        start_date="2024-11-01",
        end_date="2025-12-31",
        strategy_name="donchian_breakout",
        params={"entry_window": 72, "exit_window": 36, "allow_short": False},
        filters={},
        engine_config={"leverage": 1.0, "stop_loss_pct": None, "take_profit_pct": None},
        combos_tried=240,
        justification=(
            "Empirically reproduces the classic overfit breakout trap across 45 trades on BTCUSDT (2024-11 to 2025-12): "
            "selecting parameters after 240 grid trials delivers an appealing in-sample Sharpe (~0.91) and positive "
            "full-sample Sharpe (~0.44), yet collapses out-of-sample (OOS Sharpe ~ -0.63) with a Deflated Sharpe Ratio "
            "near 0.01 and Trust Score ~38.4."
        ),
        key_takeaway="Strong IS Sharpe hides OOS collapse once multiple-testing penalty (combos=240, DSR~0.01) is exposed.",
    ),
    GalleryCase(
        case_id="overfit_eth_ema",
        title="Exhaustively Tuned ETH EMA Crossover Collapse",
        archetype="high_is_oos_collapse_multiple_testing",
        ground_truth_verdict="likely_overfit",
        headline=False,
        symbol="ETHUSDT",
        timeframe="1h",
        start_date="2025-03-06",
        end_date="2026-03-15",
        strategy_name="ma_crossover",
        params={"ma_type": "ema", "fast": 20, "slow": 60, "allow_short": False},
        filters={},
        engine_config={"leverage": 1.0, "stop_loss_pct": None, "take_profit_pct": None},
        combos_tried=240,
        justification=(
            "Over 84 trades on ETHUSDT (2025-03 to 2026-03), EMA(20, 60) produces an attractive in-sample Sharpe (~0.80) "
            "before severely collapsing out-of-sample (OOS Sharpe ~ -3.19). With 0% profitable parameter neighbors, "
            "DSR=0.00 across 240 search combinations, and Trust Score ~4.0, it exemplifies an isolated overfit parameter peak."
        ),
        key_takeaway="0% neighbor stability plateau plus severe IS->OOS reversal proves parameter overfitting.",
    ),
    GalleryCase(
        case_id="fragile_cost_btc_don",
        title="Friction-Sensitive BTC Breakout (Fails 2x Stress)",
        archetype="cost_sensitive_edge",
        ground_truth_verdict="fragile",
        headline=False,
        symbol="BTCUSDT",
        timeframe="1h",
        start_date="2025-03-06",
        end_date="2025-11-10",
        strategy_name="donchian_breakout",
        params={"entry_window": 36, "exit_window": 18, "allow_short": False},
        filters={},
        engine_config={"leverage": 1.0, "stop_loss_pct": None, "take_profit_pct": None},
        combos_tried=4,
        justification=(
            "Looks superficially healthy at baseline 1x taker fees and trailing slippage across 50 BTCUSDT trades "
            "(Full Sharpe ~0.35, IS Sharpe ~0.51, OOS Sharpe ~0.30, 75% profitable neighbors), but under 2x execution "
            "friction the edge flips negative (2x Sharpe ~ -0.32, Trust Score ~45.4)."
        ),
        key_takeaway="Positive IS/OOS at 1x fees vanishes completely when taker fees and slippage double.",
    ),
    GalleryCase(
        case_id="fragile_cost_btc_funding",
        title="High-Turnover Funding Contrarian Eaten by Costs",
        archetype="cost_sensitive_edge",
        ground_truth_verdict="fragile",
        headline=False,
        symbol="BTCUSDT",
        timeframe="1h",
        start_date="2025-05-01",
        end_date="2026-06-01",
        strategy_name="funding_contrarian",
        params={"funding_threshold": 0.00005, "hold_bars": 24, "allow_short": True},
        filters={},
        engine_config={"leverage": 1.0, "stop_loss_pct": None, "take_profit_pct": None},
        combos_tried=4,
        justification=(
            "Fading mild 8h funding imbalances over 97 trades shows deceptively high OOS Sharpe (~1.01) and positive "
            "full-sample Sharpe (~0.34) at standard friction, yet 2x fees/slippage turn net expectancy negative "
            "(2x Sharpe ~ -0.19, Trust Score ~46.7) while suffering deep losses in range-bound regimes."
        ),
        key_takeaway="High-frequency signal edge cannot support adverse live execution slippage or wider spreads.",
    ),
    GalleryCase(
        case_id="fragile_leverage_btc_10x",
        title="10x Unprotected Trend Strategy Forced Liquidations",
        archetype="overleveraged_liquidation",
        ground_truth_verdict="fragile",
        headline=False,
        symbol="BTCUSDT",
        timeframe="1h",
        start_date="2024-11-01",
        end_date="2026-11-01",
        strategy_name="ma_crossover",
        params={"ma_type": "sma", "fast": 48, "slow": 168, "allow_short": False},
        filters={},
        engine_config={
            "leverage": 10.0,
            "stop_loss_pct": None,
            "take_profit_pct": None,
            "maintenance_margin_rate": 0.005,
        },
        combos_tried=6,
        justification=(
            "Running SMA(48, 168) at 10x leverage without a hard protective stop across 2 years of BTCUSDT hourly bars "
            "(72 trades) suffers 2 full intrabar forced liquidations, 100% Monte Carlo ruin probability, "
            "0% neighbor survival, Full Sharpe ~ -0.79, and Trust Score ~24.7."
        ),
        key_takeaway="Excessive leverage causes intrabar forced liquidations even on classic trend-following rules.",
    ),
    GalleryCase(
        case_id="regime_eth_don_highvol",
        title="Single-Regime High-Vol Range Dependent Breakout",
        archetype="single_regime_dependency",
        ground_truth_verdict="regime_dependent",
        headline=False,
        symbol="ETHUSDT",
        timeframe="1h",
        start_date="2025-03-01",
        end_date="2025-12-15",
        strategy_name="donchian_breakout",
        params={"entry_window": 36, "exit_window": 18, "allow_short": False},
        filters={},
        engine_config={"leverage": 1.0, "stop_loss_pct": None, "take_profit_pct": None},
        combos_tried=6,
        justification=(
            "Delivers misleadingly strong headline metrics on ETHUSDT (Full Sharpe ~0.56, OOS Sharpe ~2.10, "
            "2x Cost Sharpe ~0.11, Trust Score ~44.8), yet ~137% of cumulative net profit originates inside a single "
            "volatility bucket (`range_high_vol`) while `range_low_vol` (-75% share) and `trend_high_vol` (-25% share) bleed capital."
        ),
        key_takeaway="Aggregate profit relies on one volatile regime (+137% share) while losing money in calm markets.",
    ),
    GalleryCase(
        case_id="robust_eth_don_36_18",
        title="Balanced ETH Donchian Breakout (36/18)",
        archetype="clean_robust_baseline",
        ground_truth_verdict="robust",
        headline=False,
        symbol="ETHUSDT",
        timeframe="1h",
        start_date="2025-03-06",
        end_date="2025-11-10",
        strategy_name="donchian_breakout",
        params={"entry_window": 36, "exit_window": 18, "allow_short": False},
        filters={},
        engine_config={"leverage": 1.0, "stop_loss_pct": None, "take_profit_pct": None},
        combos_tried=4,
        justification=(
            "Across 52 unlevered ETHUSDT trades with minimal search (combos=4), Donchian(36, 18) maintains positive "
            "Sharpe both in-sample (~0.44) and out-of-sample (~1.50), 100% profitable neighbors, positive 2x cost-stress "
            "Sharpe (~0.21), low Monte Carlo ruin probability (~0.04), zero liquidations, and Trust Score ~55.9."
        ),
        key_takeaway="Passes OOS continuity, neighborhood stability (100%), 2x friction survival, and tail-risk checks.",
    ),
    GalleryCase(
        case_id="robust_eth_don_44_22",
        title="High-Conviction ETH Donchian Breakout (44/22)",
        archetype="clean_robust_low_turnover",
        ground_truth_verdict="robust",
        headline=False,
        symbol="ETHUSDT",
        timeframe="1h",
        start_date="2025-03-15",
        end_date="2025-12-01",
        strategy_name="donchian_breakout",
        params={"entry_window": 44, "exit_window": 22, "allow_short": False},
        filters={},
        engine_config={"leverage": 1.0, "stop_loss_pct": None, "take_profit_pct": None},
        combos_tried=4,
        justification=(
            "Slowing exits to (44, 22) produces Trust Score ~67.0, Full Sharpe ~2.10, IS Sharpe ~2.47, OOS Sharpe ~1.17, "
            "100% profitable neighbors, strong 2x cost-stress Sharpe (~1.79), ~0.01 MC ruin, and diversified positive PnL "
            "across low/high-vol range and mid-vol trend regimes. Note: its lower trade cadence (38 total, 8 OOS trades) "
            "serves as a realistic boundary test for strict minimum-sample Critic thresholds."
        ),
        key_takeaway="Strongest risk-adjusted & 2x-cost-resilient profile (~1.79), testing thin-OOS boundary discipline.",
    ),
]

GALLERY_BY_ID: dict[str, GalleryCase] = {c.case_id: c for c in GALLERY_CASES}


def get_gallery_cases() -> list[GalleryCase]:
    """Return all curated Failure Gallery cases in deterministic order."""
    return list(GALLERY_CASES)


def get_gallery_case(case_id: str) -> GalleryCase:
    """Lookup a curated Failure Gallery case by ID, raising KeyError if absent."""
    if case_id not in GALLERY_BY_ID:
        available = ", ".join(sorted(GALLERY_BY_ID))
        raise KeyError(f"Unknown gallery case '{case_id}'. Available: {available}")
    return GALLERY_BY_ID[case_id]
