"""Adversarial AI Critic (single/debate) and Closed-Loop OOS re-test API routes."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.persistence import (
    normalize_date_bound,
    persist_critic_result,
    persist_robustness_result,
    serialize_critic_report,
)
from app.api.routes.robustness import compute_and_store_robustness
from app.api.schemas import CriticAnalyzeRequest, CriticReportOut
from app.core.database import get_db
from app.critic.closed_loop import run_closed_loop, run_critic_pass
from app.data.loader import MarketDataLoader
from app.db.models import BacktestRun, CriticReportRecord
from app.engine.portfolio import EngineConfig
from app.strategies.base import StrategyFilters

router = APIRouter(tags=["critic"])


def _execute_critic_for_run(
    db: Session,
    run: BacktestRun,
    *,
    mode: Literal["single", "debate"],
    include_closed_loop: bool,
    n_mc_sims: int,
) -> CriticReportRecord:
    if include_closed_loop:
        loader = MarketDataLoader()
        loaded = loader.load_dataset(
            symbol=run.symbol,
            timeframe=run.timeframe,
            start=normalize_date_bound(run.start_ts, is_end=False),
            end=normalize_date_bound(run.end_ts, is_end=True),
        )
        cfg = EngineConfig(**(run.engine_config_json or {}))
        filters = StrategyFilters(**(run.filters_json or {}))
        combos = int(run.combos_tried or 1)
        closed = run_closed_loop(
            df=loaded.merged,
            symbol=run.symbol,
            timeframe=run.timeframe,
            strategy_name=run.strategy_name,
            params=run.params_json or {},
            cfg=cfg,
            combos_tried=combos,
            mode=mode,
            filters=filters,
            n_mc_sims=n_mc_sims,
            loader=loader,
        )
        rob_row = run.robustness_reports[0] if run.robustness_reports else persist_robustness_result(
            db,
            run_id=run.id,
            robustness_out=closed["baseline_robustness"],
            combos_tried=combos,
            n_mc_sims=n_mc_sims,
        )
        critic_out = {
            "report": closed["critic_report"],
            "verification": closed["critic_verification"],
            "debate": closed["debate"],
            "stats": closed["stats"],
        }
        return persist_critic_result(
            db,
            run_id=run.id,
            robustness_report_id=rob_row.id,
            mode=mode,
            critic_out=critic_out,
            closed_loop_iterations=closed["iterations"],
        )

    rob_row = (
        run.robustness_reports[0]
        if run.robustness_reports
        else compute_and_store_robustness(db, run, n_mc_sims=n_mc_sims)
    )
    critic_out = run_critic_pass(rob_row.evidence_pack_json, mode=mode)
    return persist_critic_result(
        db,
        run_id=run.id,
        robustness_report_id=rob_row.id,
        mode=mode,
        critic_out=critic_out,
        closed_loop_iterations=[],
    )


@router.post("/api/v1/critic/analyze", response_model=CriticReportOut)
def analyze_with_critic(
    payload: CriticAnalyzeRequest,
    db: Session = Depends(get_db),
) -> CriticReportOut:
    """Run adversarial AI Critic (single or 3-pass debate) and optional closed-loop OOS re-test."""
    run = db.get(BacktestRun, payload.run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"BacktestRun {payload.run_id} not found")

    try:
        rec = _execute_critic_for_run(
            db,
            run,
            mode=payload.mode,
            include_closed_loop=payload.include_closed_loop,
            n_mc_sims=payload.n_mc_sims,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return serialize_critic_report(rec)


@router.post("/api/v1/critic/closed-loop", response_model=CriticReportOut)
def run_critic_closed_loop(
    payload: CriticAnalyzeRequest,
    db: Session = Depends(get_db),
) -> CriticReportOut:
    """Run Critic -> whitelisted Modification -> OOS re-test -> Judge verification closed loop."""
    run = db.get(BacktestRun, payload.run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"BacktestRun {payload.run_id} not found")

    try:
        rec = _execute_critic_for_run(
            db,
            run,
            mode=payload.mode,
            include_closed_loop=True,
            n_mc_sims=payload.n_mc_sims,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return serialize_critic_report(rec)


@router.post("/api/v1/ai/critic/{run_id}", response_model=CriticReportOut)
def legacy_critic_alias(
    run_id: int,
    mode: Literal["single", "debate"] = Query(default="single"),
    include_closed_loop: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> CriticReportOut:
    return analyze_with_critic(
        CriticAnalyzeRequest(
            run_id=run_id,
            mode=mode,
            include_closed_loop=include_closed_loop,
        ),
        db=db,
    )


@router.get("/api/v1/critic/reports", response_model=list[CriticReportOut])
@router.get("/api/v1/ai/reports", response_model=list[CriticReportOut])
def list_critic_reports(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[CriticReportOut]:
    stmt = (
        select(CriticReportRecord)
        .order_by(CriticReportRecord.id.desc())
        .offset(offset)
        .limit(limit)
    )
    rows = list(db.scalars(stmt).all())
    return [serialize_critic_report(r) for r in rows]


@router.get("/api/v1/critic/reports/{report_id}", response_model=CriticReportOut)
def get_critic_report(
    report_id: int,
    db: Session = Depends(get_db),
) -> CriticReportOut:
    row = db.get(CriticReportRecord, report_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"CriticReport {report_id} not found")
    return serialize_critic_report(row)
