"""Backtest execution, history listing, inspection, and deletion routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.analysis.trust_score import run_robustness_analysis
from app.api.persistence import (
    normalize_date_bound,
    persist_backtest_result,
    persist_robustness_result,
    serialize_backtest_detail,
    serialize_backtest_summary,
)
from app.api.schemas import (
    BacktestCreateRequest,
    BacktestDetailOut,
    BacktestSummaryOut,
)
from app.core.database import get_db
from app.data.loader import MarketDataLoader
from app.db.models import BacktestRun
from app.engine.runner import run_backtest
from app.strategies.builtins import create_strategy

router = APIRouter(prefix="/api/v1/backtests", tags=["backtests"])


@router.post("", response_model=BacktestDetailOut, status_code=status.HTTP_201_CREATED)
def create_backtest(
    payload: BacktestCreateRequest,
    db: Session = Depends(get_db),
    downsample: int | None = Query(default=None, ge=50, le=20000),
) -> BacktestDetailOut:
    """Execute a deterministic event-driven backtest (and optional Trust Score analysis) and persist."""
    try:
        strategy = create_strategy(
            payload.strategy_name,
            params=payload.params,
            filters=payload.filters,
        )
        cfg = payload.engine_config.to_engine_config()
        loader = MarketDataLoader()
        loaded = loader.load_dataset(
            symbol=payload.symbol,
            timeframe=payload.timeframe,
            start=normalize_date_bound(payload.start_date, is_end=False),
            end=normalize_date_bound(payload.end_date, is_end=True),
        )
        if len(loaded.merged) < 50:
            raise ValueError("Selected date range has fewer than 50 candles.")

        start_ts = payload.start_date or loaded.merged["ts"].iloc[0].isoformat()
        end_ts = payload.end_date or loaded.merged["ts"].iloc[-1].isoformat()

        rob_out = None
        if payload.include_robustness:
            rob_out = run_robustness_analysis(
                df=loaded.merged,
                symbol=loaded.symbol,
                timeframe=loaded.timeframe,
                strategy_name=payload.strategy_name,
                params=strategy.params,
                cfg=cfg,
                combos_tried=payload.combos_tried,
                n_mc_sims=payload.n_mc_sims,
                loader=loader,
                filters=payload.filters,
                include_heatmap=payload.include_heatmap,
            )
            bt_result = rob_out["full_result"]
        else:
            bt_result = run_backtest(
                df=loaded.merged,
                strategy=strategy,
                cfg=cfg,
                timeframe=loaded.timeframe,
            )

        run = persist_backtest_result(
            db,
            symbol=loaded.symbol,
            timeframe=loaded.timeframe,
            start_ts=str(start_ts),
            end_ts=str(end_ts),
            strategy_name=payload.strategy_name,
            params=strategy.params,
            filters=payload.filters.model_dump(),
            engine_cfg=cfg,
            dataset_hash=loaded.dataset_hash,
            combos_tried=payload.combos_tried,
            bt_result=bt_result,
        )
        if rob_out is not None:
            persist_robustness_result(
                db,
                run_id=run.id,
                robustness_out=rob_out,
                combos_tried=payload.combos_tried,
                n_mc_sims=payload.n_mc_sims,
            )
            db.refresh(run)
        return serialize_backtest_detail(run, downsample=downsample)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("", response_model=list[BacktestSummaryOut])
def list_backtests(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[BacktestSummaryOut]:
    stmt = (
        select(BacktestRun)
        .order_by(BacktestRun.id.desc())
        .offset(offset)
        .limit(limit)
    )
    runs = list(db.scalars(stmt).all())
    return [serialize_backtest_summary(r) for r in runs]


@router.get("/{run_id}", response_model=BacktestDetailOut)
def get_backtest(
    run_id: int,
    downsample: int | None = Query(default=None, ge=50, le=20000),
    db: Session = Depends(get_db),
) -> BacktestDetailOut:
    run = db.get(BacktestRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"BacktestRun {run_id} not found")
    return serialize_backtest_detail(run, downsample=downsample)


@router.delete("/{run_id}", status_code=status.HTTP_200_OK)
def delete_backtest(
    run_id: int,
    db: Session = Depends(get_db),
) -> dict[str, object]:
    run = db.get(BacktestRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"BacktestRun {run_id} not found")
    db.delete(run)
    db.commit()
    return {"deleted": True, "run_id": run_id}
