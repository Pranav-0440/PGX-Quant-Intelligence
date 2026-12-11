"""SQLAlchemy 2 database engine, session factory, and declarative base."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    """SQLAlchemy 2 declarative base for ORM models."""


_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None
_configured_url: str | None = None


def _build_engine(database_url: str) -> Engine:
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    if is_sqlite and database_url not in {"sqlite://", "sqlite:///:memory:"}:
        raw_path = database_url.replace("sqlite:///", "", 1)
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        database_url,
        connect_args=connect_args,
        future=True,
        pool_pre_ping=not is_sqlite,
    )

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _enable_fk(dbapi_connection, _connection_record) -> None:
            cur = dbapi_connection.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

    return engine


def get_engine(database_url: str | None = None) -> Engine:
    """Return or initialize the cached SQLAlchemy Engine."""
    global _engine, _SessionLocal, _configured_url
    url = database_url or get_settings().database_url
    if _engine is None or _configured_url != url:
        if _engine is not None:
            _engine.dispose()
        _engine = _build_engine(url)
        _SessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=_engine, expire_on_commit=False
        )
        _configured_url = url
    return _engine


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """Return sessionmaker bound to configured database."""
    get_engine(database_url)
    assert _SessionLocal is not None
    return _SessionLocal


def init_db(database_url: str | None = None) -> None:
    """Ensure all ORM tables exist on the configured engine (SQLite & quick-start safe)."""
    import app.db.models  # noqa: F401  # register models with Base.metadata

    Base.metadata.create_all(bind=get_engine(database_url))


def get_db() -> Generator[Session, None, None]:
    """FastAPI session dependency."""
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
