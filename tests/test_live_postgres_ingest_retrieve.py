from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from context_service.connectors import ingest_local_file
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

    sample_path = REPO_ROOT / "src" / "context_service" / "examples" / "sample.md"
    engine = create_engine(settings.database_url, future=True, pool_pre_ping=True)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    try:
        with session_factory() as session:
            ingest_result = ingest_local_file(session, sample_path, settings=settings)
            session.commit()

            results = retrieve_similar_chunks(
                session,
                "stable content hashing",
                limit=3,
                settings=settings,
            )
            write_json_artifact(
                "live_postgres",
                "ingest_then_retrieve",
                payload={
                    "database_url": "postgresql+psycopg://context_service:***@localhost:8101/context_service_test_live_retrieval",
                    "ingest": ingest_result.to_dict(),
                    "query": "stable content hashing",
                    "results": [result.to_dict() for result in results],
                    "sample_path": str(sample_path),
                },
            )
    finally:
        engine.dispose()

    assert ingest_result.chunk_count >= 1
    assert ingest_result.embedding_count >= 1
    assert results
    assert results[0].citation_label == "sample.md#chunk-1"
