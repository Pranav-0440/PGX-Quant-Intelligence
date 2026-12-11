"""Failure Gallery listing, execution + DB persistence, and Critic Evaluation report routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.persistence import (
    persist_backtest_result,
    persist_critic_result,
    persist_robustness_result,
    serialize_critic_report,
    serialize_robustness,
)
from app.api.schemas import GalleryCaseOut, GalleryRunOut, GalleryRunRequest
from app.core.config import REPO_ROOT
from app.core.database import get_db
from app.db.models import BacktestRun
from app.gallery import build_engine_config, get_gallery_case, get_gallery_cases, run_gallery_case
from app.gallery.schemas import GalleryCase

router = APIRouter(prefix="/api/v1", tags=["gallery"])


def _case_with_latest(case: GalleryCase, latest_run: BacktestRun | None) -> GalleryCaseOut:
    latest_rob = latest_run.robustness_reports[0] if (latest_run and latest_run.robustness_reports) else None
    latest_crit = latest_run.critic_reports[0] if (latest_run and latest_run.critic_reports) else None
    return GalleryCaseOut(
        **case.model_dump(),
        latest_run_id=latest_run.id if latest_run else None,
        latest_trust_score=latest_rob.trust_score if latest_rob else None,
        latest_verdict=latest_crit.verdict if latest_crit else None,
        latest_verified_claims=latest_crit.verified_claims if latest_crit else None,
        latest_total_claims=latest_crit.total_claims if latest_crit else None,
    )


@router.get("/gallery", response_model=list[GalleryCaseOut])
def list_gallery_cases(db: Session = Depends(get_db)) -> list[GalleryCaseOut]:
    """List all 8 seeded Failure Gallery cases enriched with latest persisted run summary."""
    stmt = (
        select(BacktestRun)
        .where(BacktestRun.gallery_case_id.is_not(None))
        .order_by(BacktestRun.id.desc())
    )
    latest_by_case: dict[str, BacktestRun] = {}
    for run in db.scalars(stmt).all():
        if run.gallery_case_id and run.gallery_case_id not in latest_by_case:
            latest_by_case[run.gallery_case_id] = run

    return [_case_with_latest(c, latest_by_case.get(c.case_id)) for c in get_gallery_cases()]


@router.get("/gallery/{case_id}", response_model=GalleryCaseOut)
def get_gallery_case_detail(
    case_id: str,
    db: Session = Depends(get_db),
) -> GalleryCaseOut:
    try:
        case = get_gallery_case(case_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    stmt = (
        select(BacktestRun)
        .where(BacktestRun.gallery_case_id == case_id)
        .order_by(BacktestRun.id.desc())
        .limit(1)
    )
    latest_run = db.scalars(stmt).first()
    return _case_with_latest(case, latest_run)


@router.post("/gallery/{case_id}/run", response_model=GalleryRunOut)
def execute_gallery_case(
    case_id: str,
    payload: GalleryRunRequest | None = None,
    db: Session = Depends(get_db),
) -> GalleryRunOut:
    """Execute a curated Failure Gallery case through Backtest + Robustness + Critic and persist to DB."""
    try:
        case = get_gallery_case(case_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    req = payload or GalleryRunRequest()
    result = run_gallery_case(
        case_id=case_id,
        mode=req.mode,
        include_closed_loop=req.include_closed_loop,
        n_mc_sims=req.n_mc_sims,
        include_heatmap=req.include_heatmap,
    )

    rob_out = result["robustness"]
    bt_result = rob_out["full_result"]
    ev_cfg_meta = rob_out["evidence_pack"]["config"]

    run = persist_backtest_result(
        db,
        symbol=case.symbol,
        timeframe=case.timeframe,
        start_ts=case.start_date,
        end_ts=case.end_date,
        strategy_name=case.strategy_name,
        params=case.params,
        filters=ev_cfg_meta.get("filters", case.filters),
        engine_cfg=build_engine_config(case),
        dataset_hash=None,
        combos_tried=case.combos_tried,
        bt_result=bt_result,
        gallery_case_id=case.case_id,
    )
    rob_row = persist_robustness_result(
        db,
        run_id=run.id,
        robustness_out=rob_out,
        combos_tried=case.combos_tried,
        n_mc_sims=req.n_mc_sims,
    )
    crit_row = persist_critic_result(
        db,
        run_id=run.id,
        robustness_report_id=rob_row.id,
        mode=req.mode,
        critic_out=result["critic"],
        closed_loop_iterations=result["closed_loop"],
    )

    return GalleryRunOut(
        case=result["case"],
        run_id=run.id,
        report_id=crit_row.id,
        robustness_report_id=rob_row.id,
        trust_score=rob_row.trust_score,
        robustness=serialize_robustness(rob_row),
        critic=serialize_critic_report(crit_row),
    )


@router.get("/evaluation/report", tags=["evaluation"])
def get_evaluation_report_markdown() -> dict[str, object]:
    """Serve generated Critic Evaluation report Markdown if available."""
    report_path = REPO_ROOT / "docs" / "critic_evaluation.md"
    if not report_path.exists():
        return {"exists": False, "path": str(report_path), "markdown": ""}
    return {
        "exists": True,
        "path": str(report_path),
        "markdown": report_path.read_text(encoding="utf-8"),
    }
