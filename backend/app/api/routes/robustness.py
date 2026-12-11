"""Robustness & Trust Score (0-100) analysis routes and shared compute service."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.analysis.trust_score import run_robustness_analysis
from app.api.persistence import (
    normalize_date_bound,
    persist_robustness_result,
    serialize_robustness,
)
from app.api.schemas import RobustnessOut, RobustnessRunRequest
from app.core.database import get_db
from app.data.loader import MarketDataLoader
from app.db.models import BacktestRun, RobustnessReport
from app.engine.portfolio import EngineConfig
from app.strategies.base import StrategyFilters

router = APIRouter(prefix="/api/v1/backtests", tags=["robustness"])


def compute_and_store_robustness(
    db: Session,
    run: BacktestRun,
    *,
    combos_tried: int | None = None,
    n_mc_sims: int = 1000,
    train_ratio: float = 0.70,
    purge_bars: int = 24,
    include_heatmap: bool = True,
) -> RobustnessReport:
    """Rehydrate dataset/config from a persisted BacktestRun, compute Trust Score, and store."""
    loaded = MarketDataLoader().load_dataset(
        symbol=run.symbol,
        timeframe=run.timeframe,
        start=normalize_date_bound(run.start_ts, is_end=False),
        end=normalize_date_bound(run.end_ts, is_end=True),
    )
    combos = int(combos_tried or run.combos_tried or 1)
    cfg = EngineConfig(**(run.engine_config_json or {}))
    filters = StrategyFilters(**(run.filters_json or {}))

    rob_out: dict[str, Any] = run_robustness_analysis(
        df=loaded.merged,
        symbol=run.symbol,
        timeframe=run.timeframe,
        strategy_name=run.strategy_name,
        params=run.params_json or {},
        cfg=cfg,
        combos_tried=combos,
        n_mc_sims=n_mc_sims,
        train_ratio=train_ratio,
        purge_bars=purge_bars,
        filters=filters,
        include_heatmap=include_heatmap,
    )
    return persist_robustness_result(
        db,
        run_id=run.id,
        robustness_out=rob_out,
        combos_tried=combos,
        n_mc_sims=n_mc_sims,
    )


@router.post("/{run_id}/robustness", response_model=RobustnessOut)
def run_robustness_for_backtest(
    run_id: int,
    payload: RobustnessRunRequest | None = None,
    db: Session = Depends(get_db),
) -> RobustnessOut:
    run = db.get(BacktestRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"BacktestRun {run_id} not found")

    req = payload or RobustnessRunRequest()
    try:
        report = compute_and_store_robustness(
            db,
            run,
            combos_tried=req.combos_tried,
            n_mc_sims=req.n_mc_sims,
            train_ratio=req.train_ratio,
            purge_bars=req.purge_bars,
            include_heatmap=req.include_heatmap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return serialize_robustness(report)


@router.get("/{run_id}/robustness", response_model=RobustnessOut)
def get_latest_robustness_for_backtest(
    run_id: int,
    db: Session = Depends(get_db),
) -> RobustnessOut:
    run = db.get(BacktestRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"BacktestRun {run_id} not found")
    if not run.robustness_reports:
        raise HTTPException(status_code=404, detail=f"No robustness report found for BacktestRun {run_id}")
    return serialize_robustness(run.robustness_reports[0])
