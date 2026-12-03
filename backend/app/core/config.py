"""Application configuration via environment variables."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
except ImportError:  # pragma: no cover - local env fallback if pydantic-settings missing
    from pydantic import BaseModel

    class BaseSettings(BaseModel):  # type: ignore[no-redef]
        model_config = {}

        def __init__(self, **values: object) -> None:
            env_vals: dict[str, object] = {}
            for name in self.__class__.model_fields:
                key = name.upper()
                if key in os.environ:
                    env_vals[name] = os.environ[key]
            env_vals.update(values)
            super().__init__(**env_vals)

    def SettingsConfigDict(**kwargs: object) -> dict[str, object]:  # type: ignore[misc]
        return dict(kwargs)


REPO_ROOT = Path(__file__).resolve().parents[3]
IS_VERCEL = bool(os.getenv("VERCEL"))
DEFAULT_CACHE_DIR = Path("/tmp/pgx_data_cache") if IS_VERCEL else (REPO_ROOT / "data_cache")
DEFAULT_SAMPLE_DIR = (
    (Path(__file__).resolve().parents[2] / "sample_data")
    if (Path(__file__).resolve().parents[2] / "sample_data").exists()
    else (REPO_ROOT / "sample_data")
)
DEFAULT_SQLITE_PATH = DEFAULT_CACHE_DIR / "pgx.db"


class Settings(BaseSettings):
    """Environment-driven application configuration."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "PGX Quant Intelligence"
    app_version: str = "2.0.0"
    database_url: str = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"
        )
    )
    data_cache_dir: str = Field(
        default_factory=lambda: os.getenv("DATA_CACHE_DIR", str(DEFAULT_CACHE_DIR))
    )
    sample_data_dir: str = Field(
        default_factory=lambda: os.getenv("SAMPLE_DATA_DIR", str(DEFAULT_SAMPLE_DIR))
    )
    anthropic_api_key: str = Field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "")
    )
    llm_model: str = Field(
        default_factory=lambda: os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")
    )
    mock_llm: bool = Field(
        default_factory=lambda: os.getenv("MOCK_LLM", "1").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    default_maker_fee_bps: float = 4.0
    default_taker_fee_bps: float = 5.0
    default_slippage_bps: float = 2.0
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )
    cors_origin_regex: str = Field(
        default_factory=lambda: os.getenv("CORS_ORIGIN_REGEX", r"https://.*\.vercel\.app")
    )

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_database_url(cls, val: object) -> str:
        url = str(val or "").strip()
        if url.startswith("postgres://"):
            return "postgresql+psycopg2://" + url[len("postgres://") :]
        if url.startswith("postgresql://"):
            return "postgresql+psycopg2://" + url[len("postgresql://") :]
        return url

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, val: object) -> list[str]:
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
        raw = str(val or "").strip()
        if not raw:
            return ["http://localhost:3000", "http://127.0.0.1:3000"]
        if raw.startswith("["):
            parsed = json.loads(raw)
            return [str(x).strip() for x in parsed if str(x).strip()]
        return [part.strip() for part in raw.split(",") if part.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings object."""
    return Settings()
