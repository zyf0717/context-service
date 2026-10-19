from __future__ import annotations

import json
from pathlib import Path
import uuid

import typer
import uvicorn

from context_service.connectors import generate_entity_manifest
from context_service.connectors import ingest_entity_manifest
from context_service.connectors import ingest_local_path
from context_service.connectors import ingest_local_file
from context_service.config.settings import get_settings
from context_service.db import ensure_vector_extension
from context_service.db import initialize_database_resources
from context_service.db import ping_database
from context_service.db import rebuild_chunk_search_index
from context_service.db import run_database_migrations
from context_service.db import session_scope
from context_service.db import verify_database_runtime
from context_service.logging import configure_logging
from context_service.logging import get_logger
from context_service.pipeline.runtime_embedding import verify_embedding_runtime
from context_service.retrieval import DEFAULT_RETRIEVAL_QUERY
from context_service.retrieval import RetrievalMode
from context_service.retrieval import retrieve_chunks

app = typer.Typer(help="Context service operations.")
db_app = typer.Typer(help="Database bootstrap and maintenance commands.")
app.add_typer(db_app, name="db")


@app.command()
def serve(
    host: str | None = typer.Option(default=None),
    port: int | None = typer.Option(default=None),
) -> None:
    settings = get_settings()
    configure_logging(settings)
    logger = get_logger(__name__)
    logger.info("Launching uvicorn", extra={"host": host or settings.host, "port": port or settings.port})
    uvicorn.run(
        "context_service.api.main:app",
        host=host or settings.host,
        log_config=None,
        port=port or settings.port,
        reload=settings.environment == "development",
    )


@app.command("show-config")
def show_config() -> None:
    settings = get_settings()
    configure_logging(settings)
    typer.echo(settings.model_dump_json(indent=2))


@app.command("serve-embeddings")
def serve_embeddings(
    host: str = typer.Option(default="127.0.0.1"),
    port: int | None = typer.Option(default=None, min=1, max=65535),
) -> None:
    """Serve the CPU embedding model independently of Postgres and retrieval."""
    settings = get_settings()
    configure_logging(settings)
    uvicorn.run(
        "context_service.api.embeddings:app",
        host=host,
        port=port or settings.embedding_server_port,
        log_config=None,
    )


@app.command("ingest-local-file")
def ingest_local_file_command(path: Path) -> None:
    settings = get_settings()
    configure_logging(settings)
    logger = get_logger(__name__)
    embedding_runtime = verify_embedding_runtime(settings)
    for warning in embedding_runtime["warnings"]:
        logger.warning(str(warning), extra=embedding_runtime)
    verify_database_runtime(settings)

    with session_scope() as session:
        if path.expanduser().resolve().is_dir():
            result = ingest_local_path(session, path, settings=settings)
        else:
            result = ingest_local_file(session, path, settings=settings)
        session.commit()

    logger.info("Local file ingestion completed", extra=result.to_dict())
    typer.echo(json.dumps(result.to_dict(), indent=2, sort_keys=True))


@app.command("generate-entity-manifest")
def generate_entity_manifest_command(path: Path) -> None:
    settings = get_settings()
    configure_logging(settings)
    logger = get_logger(__name__)
    embedding_runtime = verify_embedding_runtime(settings)
    for warning in embedding_runtime["warnings"]:
        logger.warning(str(warning), extra=embedding_runtime)
    verify_database_runtime(settings)

    with session_scope() as session:
        result = generate_entity_manifest(session, path, settings=settings)
        session.commit()

    logger.info("Entity manifest generation completed", extra=result.to_dict())
    typer.echo(json.dumps(result.to_dict(), indent=2, sort_keys=True))


@app.command("ingest-entity-manifest")
def ingest_entity_manifest_command(path: Path) -> None:
    settings = get_settings()
    configure_logging(settings)
    logger = get_logger(__name__)
    verify_database_runtime(settings)

    with session_scope() as session:
        result = ingest_entity_manifest(session, path)
        session.commit()

    logger.info("Entity manifest ingestion completed", extra=result.to_dict())
    typer.echo(json.dumps(result.to_dict(), indent=2, sort_keys=True))


@app.command("rebuild-search-index")
def rebuild_search_index_command(
    document_id: uuid.UUID | None = typer.Option(None, "--document-id"),
) -> None:
    settings = get_settings()
    configure_logging(settings)
    verify_database_runtime(settings)

    with session_scope() as session:
        result = rebuild_chunk_search_index(session, document_id=document_id)
        session.commit()

    typer.echo(json.dumps(result.to_dict(), indent=2, sort_keys=True))


@app.command("query-similar")
def query_similar_command(
    query: str = typer.Option(DEFAULT_RETRIEVAL_QUERY, "--query"),
    limit: int = typer.Option(default=10, min=1),
    mode: RetrievalMode = typer.Option(RetrievalMode.HYBRID, "--mode"),
    debug: bool = typer.Option(False, "--debug"),
) -> None:
    settings = get_settings()
    configure_logging(settings)
    logger = get_logger(__name__)
    if mode != RetrievalMode.LEXICAL:
        embedding_runtime = verify_embedding_runtime(settings)
        for warning in embedding_runtime["warnings"]:
            logger.warning(str(warning), extra=embedding_runtime)
    verify_database_runtime(settings)

    with session_scope() as session:
        results = retrieve_chunks(session, query, limit=limit, mode=mode, debug=debug, settings=settings)

    typer.echo(json.dumps([result.to_dict() for result in results], indent=2, sort_keys=True))


@db_app.command("ping")
def db_ping_command() -> None:
    settings = get_settings()
    configure_logging(settings)
    typer.echo(json.dumps(ping_database(settings), indent=2, sort_keys=True))


@db_app.command("upgrade")
def db_upgrade_command() -> None:
    settings = get_settings()
    configure_logging(settings)
    created_vector_extension = ensure_vector_extension(settings)
    migration_target = run_database_migrations(settings)
    status = verify_database_runtime(settings)
    typer.echo(
        json.dumps(
            {
                "created_vector_extension": created_vector_extension,
                "migration_target": migration_target,
                **status,
            },
            indent=2,
            sort_keys=True,
        )
    )


@db_app.command("init")
def db_init_command() -> None:
    settings = get_settings()
    configure_logging(settings)
    typer.echo(json.dumps(initialize_database_resources(settings), indent=2, sort_keys=True))


if __name__ == "__main__":
    app()
