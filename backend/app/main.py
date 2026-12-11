"""FastAPI ASGI entrypoint aligned with Vercel Services (`/api/*`), Render, and Docker Compose."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import (
    backtests_router,
    critic_router,
    gallery_router,
    robustness_router,
    system_router,
)
from app.core.config import get_settings
from app.core.database import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="PGX Quant Intelligence API (Vercel Services / Docker / Render compatible).",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=settings.cors_origin_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(system_router)
    app.include_router(backtests_router)
    app.include_router(robustness_router)
    app.include_router(critic_router)
    app.include_router(gallery_router)

    return app


app = create_app()
