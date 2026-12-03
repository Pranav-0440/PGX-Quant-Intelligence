"""Trust Score (0-100) aggregator and structured JSON Evidence Pack builder."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.analysis.consistency import analyze_cross_consistency, analyze_regimes_and_cost_stress
from app.analysis.deflated_sharpe import compute_deflated_sharpe
from app.analysis.monte_carlo import run_monte_carlo
from app.analysis.stability import analyze_parameter_stability, compute_2d_heatmap
from app.analysis.walk_forward import evaluate_is_oos_decay
from app.data.loader import MarketDataLoader
from app.engine.portfolio import EngineConfig
from app.engine.runner import BacktestResult, run_backtest
from app.strategies.base import StrategyFilters
from app.strategies.builtins import STRATEGY_REGISTRY, create_strategy

TRUST_WEIGHTS: dict[str, float] = {
    "walk_forward": 0.25,
    "parameter_stability": 0.20,
    "monte_carlo": 0.20,
    "deflated_sharpe": 0.15,
    "cross_consistency": 0.10,
    "regime_and_costs": 0.10,
}


def extract_worst_drawdowns(
    equity_curve: list[dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Extract top K disjoint peak-to-trough drawdown episodes."""
    if not equity_curve:
        return []
    episodes: list[dict[str, Any]] = []
    peak_val = float(equity_curve[0]["equity"])
    peak_ts = str(pd.Timestamp(equity_curve[0]["ts"]).date())
    trough_val = peak_val
    trough_ts = peak_ts
    in_dd = False

    for pt in equity_curve[1:]:
        eq = float(pt["equity"])
        dt_str = str(pd.Timestamp(pt["ts"]).date())
        if eq >= peak_val:
            if in_dd and peak_val > 0:
                depth = (trough_val - peak_val) / peak_val
                if depth < -0.005:
                    episodes.append({"start": peak_ts, "end": trough_ts, "depth": float(depth)})
            peak_val = eq
            peak_ts = dt_str
            trough_val = eq
            trough_ts = dt_str
            in_dd = False
        else:
            in_dd = True
            if eq < trough_val:
                trough_val = eq
                trough_ts = dt_str

    if in_dd and peak_val > 0:
        depth = (trough_val - peak_val) / peak_val
        if depth < -0.005:
            episodes.append({"start": peak_ts, "end": trough_ts, "depth": float(depth)})

    episodes.sort(key=lambda e: e["depth"])
    return episodes[:top_k]


def _summarize_trades(trades: list[dict[str, Any]], full_res: BacktestResult) -> dict[str, Any]:
    if not trades:
        return {
            "trade_count": 0,
            "largest_win_pct_of_total_profit": 0.0,
            "avg_hold_hours": 0.0,
            "liquidation_count": 0,
            "fee_drag_pct": 0.0,
            "funding_drag_pct": 0.0,
        }
    pnls = [float(t["pnl"]) for t in trades]
    gross_wins = sum(p for p in pnls if p > 0.0)
    max_win = max((p for p in pnls if p > 0.0), default=0.0)
    largest_share = (max_win / gross_wins) if gross_wins > 0.0 else 0.0
    avg_hold = float(np.mean([float(t["holding_hours"]) for t in trades]))
    return {
        "trade_count": len(trades),
        "largest_win_pct_of_total_profit": float(largest_share),
        "avg_hold_hours": avg_hold,
        "liquidation_count": int(full_res.metrics["liquidation_count"]),
        "fee_drag_pct": float(full_res.metrics["fee_drag_pct"]),
        "funding_drag_pct": float(full_res.metrics["funding_drag_pct"]),
    }


def run_robustness_analysis(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str,
    strategy_name: str,
    params: dict[str, Any],
    cfg: EngineConfig,
    combos_tried: int = 1,
    n_mc_sims: int = 1500,
    train_ratio: float = 0.70,
    purge_bars: int = 24,
    peer_symbols: tuple[str, ...] = ("ETHUSDT",),
    loader: MarketDataLoader | None = None,
    filters: StrategyFilters | dict[str, Any] | None = None,
    include_heatmap: bool = True,
) -> dict[str, Any]:
    """Run full robustness suite, compute Trust Score (0-100), and build Critic Evidence Pack."""
    strat = create_strategy(strategy_name, params=params, filters=filters)
    full_res = run_backtest(df, strat, cfg, timeframe=timeframe)

    wf = evaluate_is_oos_decay(
        df=df,
        strategy_name=strategy_name,
        params=strat.params,
        cfg=cfg,
        timeframe=timeframe,
        train_ratio=train_ratio,
        purge_bars=purge_bars,
        filters=filters,
    )
    stab = analyze_parameter_stability(
        df=df,
        strategy_name=strategy_name,
        params=strat.params,
        cfg=cfg,
        timeframe=timeframe,
        filters=filters,
    )
    mc = run_monte_carlo(
        trades=full_res.trades,
        initial_capital=cfg.initial_capital,
        n_sims=n_mc_sims,
        block_size=5,
        seed=cfg.seed,
    )
    dsr = compute_deflated_sharpe(
        equity_curve=full_res.equity_curve,
        timeframe=timeframe,
        combos_tried=combos_tried,
        trade_count=int(full_res.metrics["trade_count"]),
    )
    cons = analyze_cross_consistency(
        df=df,
        strategy_name=strategy_name,
        params=strat.params,
        cfg=cfg,
        primary_symbol=symbol,
        peer_symbols=peer_symbols,
        timeframe=timeframe,
        loader=loader,
        filters=filters,
    )
    reg_cost = analyze_regimes_and_cost_stress(
        df=df,
        trades=full_res.trades,
        strategy_name=strategy_name,
        params=strat.params,
        cfg=cfg,
        timeframe=timeframe,
        filters=filters,
    )

    components = {
        "walk_forward": {
            "score": round(wf["score"], 2),
            "weight": TRUST_WEIGHTS["walk_forward"],
            "raw": {
                "is_sharpe": wf["is_sharpe"],
                "oos_sharpe": wf["oos_sharpe"],
                "efficiency_ratio": wf["efficiency_ratio"],
                "is_trades": wf["is_trades"],
                "oos_trades": wf["oos_trades"],
            },
            "explanation": wf["explanation"],
        },
        "parameter_stability": {
            "score": round(stab["score"], 2),
            "weight": TRUST_WEIGHTS["parameter_stability"],
            "raw": {
                "param_neighbors_profitable_pct": stab["param_neighbors_profitable_pct"],
                "neighbor_sharpe_median": stab["neighbor_sharpe_median"],
                "neighbor_sharpe_iqr": stab["neighbor_sharpe_iqr"],
                "neighbor_count": stab["neighbor_count"],
            },
            "explanation": stab["explanation"],
        },
        "monte_carlo": {
            "score": round(mc["score"], 2),
            "weight": TRUST_WEIGHTS["monte_carlo"],
            "raw": {
                "return_p5": mc["return_p5"],
                "return_p50": mc["return_p50"],
                "dd_p95": mc["dd_p95"],
                "prob_ruin": mc["prob_ruin"],
                "n_sims": mc["n_sims"],
            },
            "explanation": mc["explanation"],
        },
        "deflated_sharpe": {
            "score": round(dsr["score"], 2),
            "weight": TRUST_WEIGHTS["deflated_sharpe"],
            "raw": {
                "deflated_sharpe": dsr["deflated_sharpe"],
                "annualized_sharpe": dsr["annualized_sharpe"],
                "combos_tried": dsr["combos_tried"],
                "skewness": dsr["skewness"],
                "kurtosis": dsr["kurtosis"],
            },
            "explanation": dsr["explanation"],
        },
        "cross_consistency": {
            "score": round(cons["score"], 2),
            "weight": TRUST_WEIGHTS["cross_consistency"],
            "raw": {
                "period_profitable_pct": cons["period_profitable_pct"],
                "peer_profitable_pct": cons["peer_profitable_pct"],
            },
            "explanation": cons["explanation"],
        },
        "regime_and_costs": {
            "score": round(reg_cost["score"], 2),
            "weight": TRUST_WEIGHTS["regime_and_costs"],
            "raw": {
                "cost_2x_sharpe": reg_cost["cost_stress_2x"]["sharpe"],
                "cost_2x_return": reg_cost["cost_stress_2x"]["total_return"],
                "survives_2x": reg_cost["cost_stress_2x"]["survives_2x"],
                "max_regime_concentration": reg_cost["max_regime_concentration"],
            },
            "explanation": reg_cost["explanation"],
        },
    }

    trust_score = float(
        sum(comp["score"] * comp["weight"] for comp in components.values())
    )
    # Hard safety caps: liquidation or extreme ruin caps trust score
    if mc["prob_ruin"] > 0.25 or int(full_res.metrics["liquidation_count"]) > 0:
        trust_score = min(trust_score, 39.0)

    heatmap: dict[str, Any] | None = None
    if include_heatmap:
        schema = STRATEGY_REGISTRY[strategy_name].param_schema()
        num_keys = [k for k, sp in schema.items() if sp.type in {"int", "float"} and strat.params.get(k, 0) != 0]
        if len(num_keys) >= 2:
            xk, yk = num_keys[0], num_keys[1]
            x_sp, y_sp = schema[xk], schema[yk]
            xv0, yv0 = float(strat.params[xk]), float(strat.params[yk])
            x_vals = sorted({
                int(round(max(x_sp.min or 1, min(x_sp.max or 999, xv0 * m)))) if x_sp.type == "int" else round(max(x_sp.min or 0.0, min(x_sp.max or 999.0, xv0 * m)), 5)
                for m in (0.8, 0.9, 1.0, 1.1, 1.2)
            })
            y_vals = sorted({
                int(round(max(y_sp.min or 1, min(y_sp.max or 999, yv0 * m)))) if y_sp.type == "int" else round(max(y_sp.min or 0.0, min(y_sp.max or 999.0, yv0 * m)), 5)
                for m in (0.8, 0.9, 1.0, 1.1, 1.2)
            })
            if len(x_vals) >= 2 and len(y_vals) >= 2:
                heatmap = compute_2d_heatmap(
                    df=df,
                    strategy_name=strategy_name,
                    base_params=strat.params,
                    x_param=xk,
                    x_values=x_vals,
                    y_param=yk,
                    y_values=y_vals,
                    cfg=cfg,
                    timeframe=timeframe,
                    filters=filters,
                )

    evidence_pack = {
        "config": {
            "symbol": symbol.upper(),
            "timeframe": timeframe,
            "strategy": strategy_name,
            "params": strat.params,
            "filters": strat.filters.model_dump(),
            "fees_bps": cfg.taker_fee_bps,
            "slippage_bps": cfg.base_slippage_bps,
            "leverage": cfg.leverage,
        },
        "metrics": {
            "full": {
                "sharpe": float(full_res.metrics["sharpe"]),
                "total_return": float(full_res.metrics["total_return"]),
                "max_dd": -float(full_res.metrics["max_drawdown"]),
                "trades": int(full_res.metrics["trade_count"]),
                "win_rate": float(full_res.metrics["win_rate"]),
                "profit_factor": full_res.metrics["profit_factor"],
            },
            "is": {
                "sharpe": wf["is_sharpe"],
                "total_return": wf["is_return"],
                "max_dd": wf["is_max_dd"],
                "trades": wf["is_trades"],
            },
            "oos": {
                "sharpe": wf["oos_sharpe"],
                "total_return": wf["oos_return"],
                "max_dd": wf["oos_max_dd"],
                "trades": wf["oos_trades"],
            },
        },
        "robustness": {
            "trust_score": round(trust_score, 2),
            "oos": {
                "sharpe": wf["oos_sharpe"],
                "efficiency_ratio": wf["efficiency_ratio"],
                "trades": wf["oos_trades"],
            },
            "param_neighbors_profitable_pct": stab["param_neighbors_profitable_pct"],
            "neighbor_sharpe_median": stab["neighbor_sharpe_median"],
            "monte_carlo": {
                "return_p5": mc["return_p5"],
                "return_p50": mc["return_p50"],
                "return_p95": mc["return_p95"],
                "dd_p95": mc["dd_p95"],
                "prob_ruin": mc["prob_ruin"],
            },
            "combos_tried": int(combos_tried),
            "deflated_sharpe": dsr["deflated_sharpe"],
            "cost_stress_2x": reg_cost["cost_stress_2x"],
            "cross_period_profitable_pct": cons["period_profitable_pct"],
            "cross_asset_profitable_pct": cons["peer_profitable_pct"],
        },
        "regimes": reg_cost["regimes"],
        "worst_drawdowns": extract_worst_drawdowns(full_res.equity_curve),
        "trade_summary": _summarize_trades(full_res.trades, full_res),
    }

    return {
        "trust_score": round(trust_score, 2),
        "components": components,
        "walk_forward": {k: v for k, v in wf.items() if k not in {"is_result", "oos_result"}},
        "parameter_stability": stab,
        "heatmap": heatmap,
        "monte_carlo": mc,
        "deflated_sharpe": dsr,
        "cross_consistency": cons,
        "regime_analysis": reg_cost,
        "evidence_pack": evidence_pack,
        "full_result": full_res,
    }
