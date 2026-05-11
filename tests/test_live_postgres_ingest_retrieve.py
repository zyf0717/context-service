from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from context_service.connectors import collect_supported_local_files
from context_service.connectors import ingest_local_file
from context_service.retrieval import DEFAULT_RETRIEVAL_QUERY
from context_service.retrieval import retrieve_similar_chunks
from tests.artifacts import write_json_artifact
from tests.e2e_helpers import REPO_ROOT
from tests.e2e_helpers import bootstrap_database
from tests.e2e_helpers import database_is_available
from tests.e2e_helpers import make_host_settings
from tests.e2e_helpers import truncate_context_tables


def test_live_postgres_ingest_then_retrieve() -> None:
    settings = make_host_settings("context_service_test_live_retrieval", host_port=8101)
    if not database_is_available(settings):
        pytest.skip("Live Postgres test database on localhost:8101 is unavailable.")

    bootstrap_database(settings)
    truncate_context_tables(settings)

    examples_dir = REPO_ROOT / "src" / "context_service" / "examples"
    example_files = collect_supported_local_files(examples_dir)

    engine = create_engine(settings.database_url, future=True, pool_pre_ping=True)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    try:
        ingest_results = []
        with session_factory() as session:
            # Ingest all example files
            for example_file in example_files:
                ingest_result = ingest_local_file(session, example_file, settings=settings)
                session.commit()
                ingest_results.append({"file": example_file.name, "result": ingest_result.to_dict()})

            results = retrieve_similar_chunks(
                session,
                DEFAULT_RETRIEVAL_QUERY,
                limit=5,
                settings=settings,
            )
            write_json_artifact(
                "live_postgres",
                "ingest_then_retrieve",
                payload={
                    "database_url": "postgresql+psycopg://context_service:***@localhost:8101/context_service_test_live_retrieval",
                    "files_ingested": len(ingest_results),
                    "ingest_results": ingest_results,
                    "query": DEFAULT_RETRIEVAL_QUERY,
                    "results": [result.to_dict() for result in results],
                },
            )
    finally:
        engine.dispose()

    assert len(ingest_results) >= 3
    total_chunks = sum(r["result"]["chunk_count"] for r in ingest_results)
    total_embeddings = sum(r["result"]["embedding_count"] for r in ingest_results)
    assert total_chunks >= len(ingest_results)
    assert total_embeddings >= len(ingest_results)
    assert len(results) > 0
