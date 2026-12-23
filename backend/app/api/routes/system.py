"""System, Strategy Registry, and Market Data API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.persistence import json_safe, normalize_date_bound
from app.api.schemas import MarketDataLoadRequest
from app.core.config import get_settings
from app.core.database import get_db
from app.data.loader import MarketDataLoader
from app.strategies.base import StrategyFilters
from app.strategies.builtins import STRATEGY_REGISTRY

router = APIRouter()


@router.get("/health", tags=["system"])
@router.get("/api/health", tags=["system"])
def health(db: Session = Depends(get_db)) -> dict[str, object]:
    settings = get_settings()
    db_kind = settings.database_url.split(":", 1)[0]
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
    return {
        "status": "ok" if db_ok else "degraded",
        "database": db_kind,
        "database_connected": db_ok,
        "mock_llm": settings.mock_llm,
        "engine_version": settings.app_version,
    }


@router.get("/api/v1/strategies", tags=["strategies"])
def list_strategies() -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    default_filters = StrategyFilters().model_dump()
    for name, cls in STRATEGY_REGISTRY.items():
        schema = cls.param_schema()
        defaults = {k: sp.default for k, sp in schema.items()}
        out.append(
            {
                "name": name,
                "version": "2.0",
                "description": cls.description,
                "defaults": defaults,
                "default_filters": default_filters,
                "params": {
                    k: {
                        "min": sp.min if sp.min is not None else 0,
                        "max": sp.max if sp.max is not None else 1000,
                        "type": sp.type,
                        "default": sp.default,
                        "choices": sp.choices,
                    }
                    for k, sp in schema.items()
                },
            }
        )
    return out


@router.get("/api/v1/market-data/datasets", tags=["market-data"])
def list_datasets() -> list[dict[str, object]]:
    try:
        items = MarketDataLoader().list_datasets()
    except Exception:
        return []
    return [
        {
            "symbol": d["symbol"],
            "timeframe": d["timeframe"],
            "tier": d["source_tier"],
            "path": d["path"],
            "rows": d["quality"]["rows"],
            "start_ts": d["quality"]["start_ts"],
            "end_ts": d["quality"]["end_ts"],
            "dataset_hash": d["dataset_hash"],
            "validation": d["quality"],
        }
        for d in items
    ]


@router.post("/api/v1/market-data/load", tags=["market-data"])
def load_dataset(payload: MarketDataLoadRequest) -> dict[str, object]:
    loader = MarketDataLoader()
    start_bound = normalize_date_bound(payload.start, is_end=False)
    end_bound = normalize_date_bound(payload.end, is_end=True)
    try:
        if payload.force_refresh:
            from datetime import datetime, timezone

            s_dt = datetime.fromisoformat((start_bound or "2024-11-01T00:00:00Z").replace("Z", "+00:00"))
            e_dt = datetime.fromisoformat((end_bound or datetime.now(timezone.utc).isoformat()).replace("Z", "+00:00"))
            loaded = loader.download_and_cache(
                symbol=payload.symbol,
                timeframe=payload.timeframe,
                start_dt=s_dt,
                end_dt=e_dt,
                force_refresh=True,
            )
        else:
            loaded = loader.load_dataset(
                symbol=payload.symbol,
                timeframe=payload.timeframe,
                start=start_bound,
                end=end_bound,
            )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "symbol": loaded.symbol,
        "timeframe": loaded.timeframe,
        "tier": loaded.source_tier,
        "rows": len(loaded.merged),
        "dataset_hash": loaded.dataset_hash,
        "validation": json_safe(loaded.quality),
    }
