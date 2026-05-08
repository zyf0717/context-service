import json

from typer.testing import CliRunner

from context_service.cli.main import app
from context_service.config.settings import Settings
from context_service.db.bootstrap import get_admin_database_url


runner = CliRunner()


def test_get_admin_database_url_derives_postgres_database() -> None:
    settings = Settings(
        database_url="postgresql+psycopg://context_service:secret@localhost:5432/context_service",
    )

    admin_database_url = get_admin_database_url(settings)

    assert admin_database_url == "postgresql+psycopg://context_service:secret@localhost:5432/postgres"


def test_get_admin_database_url_uses_override() -> None:
    settings = Settings(
        database_admin_url="postgresql+psycopg://admin:secret@localhost:5432/postgres",
        database_url="postgresql+psycopg://context_service:secret@localhost:5432/context_service",
    )

    assert get_admin_database_url(settings) == settings.database_admin_url


def test_db_ping_command_outputs_json(monkeypatch) -> None:
    monkeypatch.setattr("context_service.cli.main.configure_logging", lambda *_: None)
    monkeypatch.setattr(
        "context_service.cli.main.ping_database",
        lambda *_: {
            "current_database": "context_service",
            "database_url": "postgresql+psycopg://context_service:***@localhost:5432/context_service",
            "drivername": "postgresql+psycopg",
            "status": "ok",
            "vector_extension_installed": True,
        },
    )

    result = runner.invoke(app, ["db", "ping"])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["vector_extension_installed"] is True


def test_db_init_command_outputs_json(monkeypatch) -> None:
    monkeypatch.setattr("context_service.cli.main.configure_logging", lambda *_: None)
    monkeypatch.setattr(
        "context_service.cli.main.initialize_database_resources",
        lambda *_: {
            "created_database": True,
            "current_database": "context_service",
            "database_url": "postgresql+psycopg://context_service:***@localhost:5432/context_service",
            "drivername": "postgresql+psycopg",
            "migration_target": "head",
            "status": "ok",
            "vector_extension_installed": True,
        },
    )

    result = runner.invoke(app, ["db", "init"])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["created_database"] is True


def test_db_upgrade_command_outputs_json(monkeypatch) -> None:
    monkeypatch.setattr("context_service.cli.main.configure_logging", lambda *_: None)
    monkeypatch.setattr("context_service.cli.main.ensure_vector_extension", lambda *_: False)
    monkeypatch.setattr("context_service.cli.main.run_database_migrations", lambda *_: "head")
    monkeypatch.setattr(
        "context_service.cli.main.verify_database_runtime",
        lambda *_: {
            "configured_embedding_backend": "hashing",
            "configured_embedding_dimensions": 384,
            "configured_embedding_model": "hashing-v1",
            "current_database": "context_service",
            "database_url": "postgresql+psycopg://context_service:***@localhost:5432/context_service",
            "drivername": "postgresql+psycopg",
            "embedding_vector_type": "vector(384)",
            "expected_embedding_vector_type": "vector(384)",
            "missing_tables": [],
            "required_tables": [
                "alembic_version",
                "source_files",
                "documents",
                "chunks",
                "embeddings",
            ],
            "status": "ok",
            "vector_extension_installed": True,
        },
    )

    result = runner.invoke(app, ["db", "upgrade"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["created_vector_extension"] is False
    assert payload["migration_target"] == "head"
