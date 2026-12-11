"""FastAPI route package."""

from app.api.routes.backtests import router as backtests_router
from app.api.routes.critic import router as critic_router
from app.api.routes.gallery import router as gallery_router
from app.api.routes.robustness import router as robustness_router
from app.api.routes.system import router as system_router

__all__ = [
    "backtests_router",
    "critic_router",
    "gallery_router",
    "robustness_router",
    "system_router",
]
