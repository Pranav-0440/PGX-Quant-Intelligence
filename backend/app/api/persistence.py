"""Shared database persistence and JSON-safe serialization helpers for Phase 5 routes."""

from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sqlalchemy import insert
from sqlalchemy.orm import Session

from app.api.schemas import (
    BacktestDetailOut,
    BacktestSummaryOut,
    CriticReportOut,
    RobustnessOut,
)
from app.db.models import (
    BacktestRun,
    CriticReportRecord,
    EquityPointRecord,
    RobustnessReport,
    TradeRecord,
)
from app.engine.portfolio import EngineConfig
from app.engine.runner import BacktestResult


def json_safe(value: Any) -> Any:
    """Recursively convert numpy, pandas, dataclass, and Pydantic objects into strict JSON types."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (np.floating,)):
        fval = float(value)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, BaseModel):
        return json_safe(value.model_dump())
    if is_dataclass(value) and not isinstance(value, type):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return str(value)


def normalize_date_bound(raw: str | None, is_end: bool = False) -> str | None:
    """Normalize plain YYYY-MM-DD dates into UTC ISO timestamps for MarketDataLoader filtering."""
    if raw is None or not raw.strip():
        return None
    s = raw.strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return f"{s}T23:59:59Z" if is_end else f"{s}T00:00:00Z"
    return s


def persist_backtest_result(
    db: Session,
    *,
    symbol: str,
    timeframe: str,
    start_ts: str,
    end_ts: str,
    strategy_name: str,
    params: dict[str, Any],
    filters: dict[str, Any],
    engine_cfg: EngineConfig,
    dataset_hash: str | None,
    combos_tried: int,
    bt_result: BacktestResult,
    gallery_case_id: str | None = None,
) -> BacktestRun:
    """Persist BacktestRun plus bulk TradeRecord and EquityPointRecord rows."""
    m = bt_result.metrics
    pf_raw = m.get("profit_factor")
    pf_val = float(pf_raw) if (pf_raw is not None and math.isfinite(float(pf_raw))) else None

    run = BacktestRun(
        gallery_case_id=gallery_case_id,
        status="completed",
        symbol=symbol.upper(),
        timeframe=timeframe,
        start_ts=start_ts,
        end_ts=end_ts,
        strategy_name=strategy_name,
        params_json=json_safe(params),
        filters_json=json_safe(filters),
        engine_config_json=json_safe(engine_cfg),
        dataset_hash=dataset_hash,
        combos_tried=int(combos_tried),
        halted_by_kill_switch=bool(bt_result.halted_by_kill_switch),
        total_return=float(m["total_return"]),
        cagr=float(m["cagr"]),
        sharpe=float(m["sharpe"]),
        sortino=float(m["sortino"]),
        calmar=float(m["calmar"]),
        max_drawdown=float(m["max_drawdown"]),
        win_rate=float(m["win_rate"]),
        profit_factor=pf_val,
        trade_count=int(m["trade_count"]),
        liquidation_count=int(m["liquidation_count"]),
        total_fees=float(m["total_fees"]),
        total_funding_paid=float(m["total_funding_paid"]),
        final_equity=float(m["final_equity"]),
        benchmark_return=float(m["benchmark_return"]),
        metrics_json=json_safe(m),
    )
    db.add(run)
    db.flush()

    if bt_result.trades:
        trade_rows = [
            {
                "run_id": run.id,
                "side": str(t["side"]),
                "entry_ts": json_safe(t["entry_ts"]),
                "exit_ts": json_safe(t["exit_ts"]),
                "entry_price": float(t["entry_price"]),
                "exit_price": float(t["exit_price"]),
                "qty": float(t["qty"]),
                "leverage": float(t["leverage"]),
                "fees": float(t["fees"]),
                "slippage_cost": float(t["slippage_cost"]),
                "funding_paid": float(t["funding_paid"]),
                "gross_pnl": float(t["gross_pnl"]),
                "pnl": float(t["pnl"]),
                "return_on_margin": float(t["return_on_margin"]),
                "mae": float(t["mae"]),
                "mfe": float(t["mfe"]),
                "holding_hours": float(t["holding_hours"]),
                "holding_bars": int(t["holding_bars"]),
                "regime_at_entry": str(t.get("regime_at_entry", "unknown")),
                "reason": str(t.get("reason", "signal")),
                "liquidated": bool(t.get("liquidated", False)),
            }
            for t in bt_result.trades
        ]
        db.execute(insert(TradeRecord), trade_rows)

    if bt_result.equity_curve:
        eq_rows = [
            {
                "run_id": run.id,
                "bar_index": idx,
                "ts": json_safe(pt["ts"]),
                "equity": float(pt["equity"]),
                "wallet_balance": float(pt["wallet_balance"]),
                "free_cash": float(pt["free_cash"]),
                "position_value": float(pt["position_value"]),
                "drawdown": float(pt["drawdown"]),
            }
            for idx, pt in enumerate(bt_result.equity_curve)
        ]
        db.execute(insert(EquityPointRecord), eq_rows)

    db.commit()
    db.refresh(run)
    return run


def persist_robustness_result(
    db: Session,
    *,
    run_id: int,
    robustness_out: dict[str, Any],
    combos_tried: int,
    n_mc_sims: int,
) -> RobustnessReport:
    """Persist RobustnessReport linked to an existing BacktestRun."""
    row = RobustnessReport(
        run_id=run_id,
        trust_score=float(robustness_out["trust_score"]),
        combos_tried=int(combos_tried),
        n_mc_sims=int(n_mc_sims),
        components_json=json_safe(robustness_out["components"]),
        walk_forward_json=json_safe(robustness_out["walk_forward"]),
        parameter_stability_json=json_safe(robustness_out["parameter_stability"]),
        heatmap_json=json_safe(robustness_out.get("heatmap")),
        monte_carlo_json=json_safe(robustness_out["monte_carlo"]),
        deflated_sharpe_json=json_safe(robustness_out["deflated_sharpe"]),
        cross_consistency_json=json_safe(robustness_out["cross_consistency"]),
        regime_analysis_json=json_safe(robustness_out["regime_analysis"]),
        evidence_pack_json=json_safe(robustness_out["evidence_pack"]),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def persist_critic_result(
    db: Session,
    *,
    run_id: int,
    robustness_report_id: int | None,
    mode: str,
    critic_out: dict[str, Any],
    closed_loop_iterations: list[Any] | None = None,
) -> CriticReportRecord:
    """Persist AI CriticReportRecord with verification metadata, debate trace, and closed loop iterations."""
    report = critic_out["report"]
    verification = critic_out["verification"]
    stats = critic_out.get("stats", [])
    last_stat = stats[-1] if stats else None

    provider = str(getattr(last_stat, "provider", "mock") if last_stat is not None else "mock")
    model = str(getattr(last_stat, "model", "mock") if last_stat is not None else "mock")
    is_mock = bool(getattr(last_stat, "is_mock", True) if last_stat is not None else True)

    rec = CriticReportRecord(
        run_id=run_id,
        robustness_report_id=robustness_report_id,
        mode=mode,
        verdict=str(report.verdict),
        confidence=str(report.confidence),
        provider=provider,
        model=model,
        is_mock=is_mock,
        total_claims=int(verification.total_claims),
        verified_claims=int(verification.verified_claims),
        verification_rate=float(verification.verification_rate),
        report_json=json_safe(report),
        verification_json=json_safe(verification),
        debate_json=json_safe(critic_out.get("debate", [])),
        stats_json=json_safe(stats),
        closed_loop_json=json_safe(closed_loop_iterations or []),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def serialize_robustness(row: RobustnessReport) -> RobustnessOut:
    return RobustnessOut(
        id=row.id,
        run_id=row.run_id,
        trust_score=row.trust_score,
        combos_tried=row.combos_tried,
        n_mc_sims=row.n_mc_sims,
        components=row.components_json,
        walk_forward=row.walk_forward_json,
        parameter_stability=row.parameter_stability_json,
        heatmap=row.heatmap_json,
        monte_carlo=row.monte_carlo_json,
        deflated_sharpe=row.deflated_sharpe_json,
        cross_consistency=row.cross_consistency_json,
        regime_analysis=row.regime_analysis_json,
        evidence_pack=row.evidence_pack_json,
        created_at=row.created_at,
    )


def serialize_critic_report(row: CriticReportRecord) -> CriticReportOut:
    return CriticReportOut(
        id=row.id,
        run_id=row.run_id,
        robustness_report_id=row.robustness_report_id,
        mode=row.mode,
        verdict=row.verdict,
        confidence=row.confidence,
        provider=row.provider,
        model=row.model,
        is_mock=row.is_mock,
        total_claims=row.total_claims,
        verified_claims=row.verified_claims,
        verification_rate=row.verification_rate,
        report=row.report_json,
        verification=row.verification_json,
        debate=row.debate_json,
        stats=row.stats_json,
        closed_loop=row.closed_loop_json,
        created_at=row.created_at,
    )


def serialize_backtest_summary(run: BacktestRun) -> BacktestSummaryOut:
    latest_rob = run.robustness_reports[0] if run.robustness_reports else None
    latest_crit = run.critic_reports[0] if run.critic_reports else None
    return BacktestSummaryOut(
        id=run.id,
        gallery_case_id=run.gallery_case_id,
        status=run.status,
        error_message=run.error_message,
        symbol=run.symbol,
        timeframe=run.timeframe,
        start_ts=run.start_ts,
        end_ts=run.end_ts,
        strategy_name=run.strategy_name,
        params=run.params_json,
        filters=run.filters_json,
        engine_config=run.engine_config_json,
        dataset_hash=run.dataset_hash,
        combos_tried=run.combos_tried,
        halted_by_kill_switch=run.halted_by_kill_switch,
        total_return=run.total_return,
        cagr=run.cagr,
        sharpe=run.sharpe,
        sortino=run.sortino,
        calmar=run.calmar,
        max_drawdown=run.max_drawdown,
        win_rate=run.win_rate,
        profit_factor=run.profit_factor,
        trade_count=run.trade_count,
        liquidation_count=run.liquidation_count,
        total_fees=run.total_fees,
        total_funding_paid=run.total_funding_paid,
        final_equity=run.final_equity,
        benchmark_return=run.benchmark_return,
        latest_trust_score=latest_rob.trust_score if latest_rob else None,
        latest_verdict=latest_crit.verdict if latest_crit else None,
        latest_verified_claims=latest_crit.verified_claims if latest_crit else None,
        latest_total_claims=latest_crit.total_claims if latest_crit else None,
        created_at=run.created_at,
    )


def _downsample_points(points: list[dict[str, Any]], max_points: int | None) -> list[dict[str, Any]]:
    if max_points is None or len(points) <= max_points:
        return points
    indices = np.linspace(0, len(points) - 1, num=max_points, dtype=int)
    seen: set[int] = set()
    out: list[dict[str, Any]] = []
    for i in indices:
        idx = int(i)
        if idx not in seen:
            seen.add(idx)
            out.append(points[idx])
    return out


def serialize_backtest_detail(
    run: BacktestRun, downsample: int | None = None
) -> BacktestDetailOut:
    summary = serialize_backtest_summary(run)
    trades = [
        {
            "id": t.id,
            "side": t.side,
            "entry_ts": t.entry_ts,
            "exit_ts": t.exit_ts,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "qty": t.qty,
            "leverage": t.leverage,
            "fees": t.fees,
            "slippage_cost": t.slippage_cost,
            "funding_paid": t.funding_paid,
            "gross_pnl": t.gross_pnl,
            "pnl": t.pnl,
            "return_on_margin": t.return_on_margin,
            "mae": t.mae,
            "mfe": t.mfe,
            "holding_hours": t.holding_hours,
            "holding_bars": t.holding_bars,
            "regime_at_entry": t.regime_at_entry,
            "reason": t.reason,
            "liquidated": t.liquidated,
        }
        for t in run.trades
    ]
    eq_pts = [
        {
            "ts": pt.ts,
            "equity": pt.equity,
            "wallet_balance": pt.wallet_balance,
            "free_cash": pt.free_cash,
            "position_value": pt.position_value,
            "drawdown": pt.drawdown,
        }
        for pt in run.equity_points
    ]
    eq_pts = _downsample_points(eq_pts, downsample)

    latest_rob = serialize_robustness(run.robustness_reports[0]) if run.robustness_reports else None
    latest_crit = serialize_critic_report(run.critic_reports[0]) if run.critic_reports else None

    return BacktestDetailOut(
        **summary.model_dump(),
        metrics=run.metrics_json,
        trades=trades,
        equity_curve=eq_pts,
        robustness=latest_rob,
        critic_report=latest_crit,
    )
