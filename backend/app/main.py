"""FastAPI ASGI entrypoint aligned with Vercel Services (`/api/*`), Render, and Docker Compose."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.data.loader import MarketDataLoader
from app.strategies.builtins import STRATEGY_REGISTRY


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="PGX Quant Intelligence API (Vercel Services / Docker / Render compatible).",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=settings.cors_origin_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", tags=["system"])
    @app.get("/api/health", tags=["system"])
    def health() -> dict[str, object]:
        db_kind = settings.database_url.split(":", 1)[0]
        return {
            "status": "ok",
            "database": db_kind,
            "mock_llm": settings.mock_llm,
            "engine_version": settings.app_version,
        }

    @app.get("/api/v1/strategies", tags=["strategies"])
    def list_strategies() -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for name, cls in STRATEGY_REGISTRY.items():
            schema = cls.param_schema()
            defaults = {k: sp.default for k, sp in schema.items()}
            out.append(
                {
                    "name": name,
                    "version": "2.0",
                    "description": cls.description,
                    "defaults": defaults,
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

    @app.get("/api/v1/market-data/datasets", tags=["market-data"])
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

    @app.get("/api/v1/backtests", tags=["backtests"])
    def list_backtests_placeholder() -> list[dict[str, object]]:
        return []

    @app.get("/api/v1/optimization", tags=["optimization"])
    def list_optimizations_placeholder() -> list[dict[str, object]]:
        return []

    @app.get("/api/v1/ai/reports", tags=["ai"])
    def list_ai_reports_placeholder() -> list[dict[str, object]]:
        return []

    return app


app = create_app()
