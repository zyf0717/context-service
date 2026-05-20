from __future__ import annotations

from contextlib import contextmanager
import uuid

from fastapi.testclient import TestClient

from context_service.api.main import create_app
from context_service.retrieval import RetrievalMode
from context_service.retrieval.vector_search import RetrievedChunk
from tests.artifacts import write_json_artifact


def test_healthcheck(monkeypatch) -> None:
    monkeypatch.setattr("context_service.api.main.verify_embedding_runtime", lambda *_: {"warnings": []})
    with TestClient(create_app(enable_db_lifecycle=False)) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_retrieve_endpoint_returns_ranked_chunks(monkeypatch) -> None:
    monkeypatch.setattr("context_service.api.main.verify_embedding_runtime", lambda *_: {"warnings": []})

    @contextmanager
    def fake_session_scope():
        yield object()

    monkeypatch.setattr("context_service.api.router.session_scope", fake_session_scope)
    monkeypatch.setattr(
        "context_service.api.router.retrieve_chunks",
        lambda *_args, **_kwargs: [
            RetrievedChunk(
                chunk_id=str(uuid.uuid4()),
                chunk_index=0,
                content="Stable retrieval content.",
                content_hash="abc123",
                citation_label="sample.md#chunk-1",
                distance=0.123,
                document_id=str(uuid.uuid4()),
                embedding_model="hashing-v1",
                mime_type="text/markdown",
                source_file_id=str(uuid.uuid4()),
                source_uri="file:///tmp/sample.md",
                title="sample.md",
                retrieval_legs=["vector"],
                vector_rank=1,
            )
        ],
    )

    with TestClient(create_app(enable_db_lifecycle=False)) as client:
        response = client.post("/api/retrieve", json={"query": "stable retrieval", "limit": 3})

    write_json_artifact(
        "retrieval_endpoint",
        "retrieve_endpoint_returns_ranked_chunks",
        payload=response.json(),
    )
    assert response.status_code == 200
    assert response.json()["query"] == "stable retrieval"
    assert response.json()["limit"] == 3
    assert response.json()["mode"] == RetrievalMode.SEMANTIC
    assert response.json()["results"][0]["citation_label"] == "sample.md#chunk-1"


def test_retrieve_endpoint_validates_request(monkeypatch) -> None:
    monkeypatch.setattr("context_service.api.main.verify_embedding_runtime", lambda *_: {"warnings": []})
    with TestClient(create_app(enable_db_lifecycle=False)) as client:
        response = client.post("/api/retrieve", json={"query": "", "limit": 0})

    assert response.status_code == 422


def test_app_startup_uses_runtime_verification(monkeypatch) -> None:
    db_calls: list[object] = []
    embedding_calls: list[object] = []

    monkeypatch.setattr(
        "context_service.api.main.verify_database_runtime",
        lambda settings: db_calls.append(settings),
    )
    monkeypatch.setattr(
        "context_service.api.main.verify_embedding_runtime",
        lambda settings: embedding_calls.append(settings) or {"warnings": []},
    )

    with TestClient(create_app(enable_db_lifecycle=True)) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert len(embedding_calls) == 1
    assert len(db_calls) == 1
