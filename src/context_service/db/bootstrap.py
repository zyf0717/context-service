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
from context_service.pipeline.embedding import DEFAULT_PERSISTED_EMBEDDING_DIMENSIONS
from context_service.pipeline.embedding import validate_persisted_embedding_configuration


REQUIRED_CONTEXT_TABLES = (
    "alembic_version",
    "source_files",
    "documents",
    "chunks",
    "embeddings",
)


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


def ensure_vector_extension(settings: Settings | None = None) -> bool:
    active_settings = settings or get_settings()
    _require_postgresql_url(active_settings.database_url)
    engine = _create_engine(
        active_settings.database_url,
        active_settings.database_connect_timeout,
    )
    try:
        with engine.begin() as connection:
            extension_installed = _vector_extension_installed(connection)
            if extension_installed:
                return False
            if not active_settings.database_auto_create_vector_extension:
                raise RuntimeError("pgvector extension is not installed in the target database.")
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            if not _vector_extension_installed(connection):
                raise RuntimeError("pgvector extension is not installed in the target database.")
            return True
    finally:
        engine.dispose()


def verify_database_runtime(settings: Settings | None = None) -> dict[str, Any]:
    active_settings = settings or get_settings()
    validate_persisted_embedding_configuration(
        embedding_backend=active_settings.embedding_backend,
        embedding_model_name=active_settings.embedding_model_name,
        embedding_dimensions=active_settings.embedding_dimensions,
    )
    database_url = _require_postgresql_url(active_settings.database_url)
    engine = _create_engine(
        active_settings.database_url,
        active_settings.database_connect_timeout,
    )
    expected_vector_type = f"vector({DEFAULT_PERSISTED_EMBEDDING_DIMENSIONS})"
    try:
        with engine.connect() as connection:
            current_database = connection.execute(text("SELECT current_database()")).scalar_one()
            vector_extension_installed = _vector_extension_installed(connection)
            if not vector_extension_installed:
                raise RuntimeError("pgvector extension is not installed in the target database.")

            present_tables = set(
                connection.execute(
                    text(
                        """
                        SELECT table_name
                        FROM information_schema.tables
                        WHERE table_schema = current_schema()
                        """
                    )
                ).scalars()
            )
            missing_tables = [
                table_name for table_name in REQUIRED_CONTEXT_TABLES if table_name not in present_tables
            ]
            if missing_tables:
                missing = ", ".join(missing_tables)
                raise RuntimeError(
                    f"Context service schema is incomplete; missing required tables: {missing}."
                )

            embedding_vector_type = connection.execute(
                text(
                    """
                    SELECT format_type(attribute.atttypid, attribute.atttypmod)
                    FROM pg_attribute AS attribute
                    JOIN pg_class AS class ON class.oid = attribute.attrelid
                    JOIN pg_namespace AS namespace ON namespace.oid = class.relnamespace
                    WHERE namespace.nspname = current_schema()
                      AND class.relname = 'embeddings'
                      AND attribute.attname = 'embedding_values'
                      AND attribute.attnum > 0
                      AND NOT attribute.attisdropped
                    """
                )
            ).scalar_one_or_none()
            if embedding_vector_type != expected_vector_type:
                raise RuntimeError(
                    "Context service embeddings column has incompatible dimensions: "
                    f"expected {expected_vector_type}, got {embedding_vector_type or '<missing>'}."
                )

            return {
                "configured_embedding_backend": active_settings.embedding_backend,
                "configured_embedding_dimensions": active_settings.embedding_dimensions,
                "configured_embedding_model": active_settings.embedding_model_name,
                "current_database": current_database,
                "database_url": database_url.render_as_string(hide_password=True),
                "drivername": database_url.drivername,
                "embedding_vector_type": embedding_vector_type,
                "expected_embedding_vector_type": expected_vector_type,
                "missing_tables": missing_tables,
                "required_tables": list(REQUIRED_CONTEXT_TABLES),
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
    created_vector_extension = ensure_vector_extension(active_settings)
    migration_target = run_database_migrations(active_settings)
    status = verify_database_runtime(active_settings)

    return {
        "created_database": created_database,
        "created_vector_extension": created_vector_extension,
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


def _vector_extension_installed(connection) -> bool:
    return (
        connection.execute(text("SELECT extname FROM pg_extension WHERE extname = 'vector'"))
        .scalar_one_or_none()
        is not None
    )
