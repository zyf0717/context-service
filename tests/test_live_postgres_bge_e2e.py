from __future__ import annotations

import importlib.util
import os

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from context_service.config.settings import Settings
from context_service.connectors import ingest_local_file
from context_service.retrieval import retrieve_similar_chunks
from context_service.pipeline import BGE_SMALL_EN_V1_5_MODEL
from context_service.pipeline import BGE_SMALL_EN_V1_5_QUERY_PREFIX
from context_service.pipeline import DEFAULT_PERSISTED_EMBEDDING_DIMENSIONS
from tests.artifacts import write_json_artifact
from tests.e2e_helpers import REPO_ROOT
from tests.e2e_helpers import bootstrap_database
from tests.e2e_helpers import database_is_available
from tests.e2e_helpers import truncate_context_tables


@pytest.mark.skipif(
    os.environ.get("RUN_BGE_LIVE_DB_E2E") != "1",
    reason="Set RUN_BGE_LIVE_DB_E2E=1 to run the live BGE/Postgres verification.",
)
def test_live_postgres_bge_small_en_v1_5_ingest_then_retrieve() -> None:
    if importlib.util.find_spec("sentence_transformers") is None:
        pytest.skip("sentence-transformers is not installed in the active environment.")

    settings = Settings(
        database_admin_url="postgresql+psycopg://context_service:context_service@localhost:8101/postgres",
        database_check_on_startup=False,
        database_url="postgresql+psycopg://context_service:context_service@localhost:8101/context_service_test_live_bge",
        embedding_backend="sentence_transformer",
        embedding_cache_directory="tmp/models",
        embedding_device="cpu",
        embedding_dimensions=DEFAULT_PERSISTED_EMBEDDING_DIMENSIONS,
        embedding_model_name=BGE_SMALL_EN_V1_5_MODEL,
        embedding_query_prefix=BGE_SMALL_EN_V1_5_QUERY_PREFIX,
        environment="test",
    )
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
                "live_postgres_bge",
                "ingest_then_retrieve",
                payload={
                    "database_url": "postgresql+psycopg://context_service:***@localhost:8101/context_service_test_live_bge",
                    "embedding_backend": settings.embedding_backend,
                    "embedding_model_name": settings.embedding_model_name,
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
