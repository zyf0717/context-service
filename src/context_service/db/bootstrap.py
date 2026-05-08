from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.engine import URL
from sqlalchemy.engine import make_url

from context_service.config.settings import Settings
from context_service.config.settings import get_settings


def get_admin_database_url(settings: Settings | None = None) -> str:
    active_settings = settings or get_settings()
    if active_settings.database_admin_url:
        return active_settings.database_admin_url

    database_url = _require_postgresql_url(active_settings.database_url)
    return database_url.set(database="postgres").render_as_string(hide_password=False)


def ensure_database_exists(settings: Settings | None = None) -> bool:
    active_settings = settings or get_settings()
    database_url = _require_postgresql_url(active_settings.database_url)
    target_database = database_url.database
    if not target_database:
        raise RuntimeError("Context service database URL must include a target database name.")

    admin_engine = _create_engine(
        get_admin_database_url(active_settings),
        active_settings.database_connect_timeout,
        autocommit=True,
    )
    try:
        with admin_engine.connect() as connection:
            database_exists = connection.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :database_name"),
                {"database_name": target_database},
            ).scalar_one_or_none()
            if database_exists is not None:
                return False

            quoted_database = connection.dialect.identifier_preparer.quote(target_database)
            connection.execute(text(f"CREATE DATABASE {quoted_database}"))
            return True
    finally:
        admin_engine.dispose()


def ping_database(settings: Settings | None = None) -> dict[str, Any]:
    active_settings = settings or get_settings()
    database_url = _require_postgresql_url(active_settings.database_url)
    engine = _create_engine(
        active_settings.database_url,
        active_settings.database_connect_timeout,
    )
    try:
        with engine.connect() as connection:
            current_database = connection.execute(text("SELECT current_database()")).scalar_one()
            vector_extension_installed = (
                connection.execute(
                    text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
                ).scalar_one_or_none()
                is not None
            )
            return {
                "current_database": current_database,
                "database_url": database_url.render_as_string(hide_password=True),
                "drivername": database_url.drivername,
                "status": "ok",
                "vector_extension_installed": vector_extension_installed,
            }
    finally:
        engine.dispose()


def run_database_migrations(settings: Settings | None = None) -> str:
    active_settings = settings or get_settings()
    config = Config(str(_resolve_alembic_config_path()))
    config.set_main_option("sqlalchemy.url", active_settings.database_url)
    command.upgrade(config, "head")
    return "head"


def initialize_database_resources(settings: Settings | None = None) -> dict[str, Any]:
    active_settings = settings or get_settings()
    created_database = ensure_database_exists(active_settings)
    migration_target = run_database_migrations(active_settings)
    status = ping_database(active_settings)
    if not status["vector_extension_installed"]:
        raise RuntimeError("pgvector extension is not installed in the target database.")

    return {
        "created_database": created_database,
        "migration_target": migration_target,
        **status,
    }


def _create_engine(
    database_url: str,
    connect_timeout: int,
    *,
    autocommit: bool = False,
) -> Engine:
    connect_args: dict[str, int] = {}
    if database_url.startswith("postgresql"):
        connect_args["connect_timeout"] = connect_timeout

    engine_kwargs: dict[str, Any] = {
        "connect_args": connect_args,
        "future": True,
        "pool_pre_ping": True,
    }
    if autocommit:
        engine_kwargs["isolation_level"] = "AUTOCOMMIT"

    return create_engine(database_url, **engine_kwargs)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_alembic_config_path() -> Path:
    env_path = os.environ.get("CONTEXT_SERVICE_ALEMBIC_INI")
    if env_path:
        candidate = Path(env_path).expanduser().resolve()
        if candidate.is_file():
            return candidate

    candidates = [
        Path.cwd() / "alembic.ini",
        _project_root() / "alembic.ini",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise RuntimeError("Could not locate alembic.ini for database migrations.")


def _require_postgresql_url(database_url: str) -> URL:
    parsed_url = make_url(database_url)
    if not parsed_url.drivername.startswith("postgresql"):
        raise RuntimeError("Context service requires a PostgreSQL database URL.")
    return parsed_url
