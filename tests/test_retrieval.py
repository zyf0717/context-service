from __future__ import annotations

import uuid

import pytest

from context_service.config.settings import Settings
from context_service.retrieval import retrieve_similar_chunks
from tests.artifacts import write_json_artifact


class FakeMappingsResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


class FakeExecuteResult:
    def __init__(self, rows):
        self._rows = rows

    def mappings(self):
        return FakeMappingsResult(self._rows)


class FakeSession:
    def __init__(self, rows):
        self.rows = rows
        self.statement = None

    def execute(self, statement):
        self.statement = statement
        return FakeExecuteResult(self.rows)


def test_retrieve_similar_chunks_maps_ranked_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {
            "chunk_id": uuid.uuid4(),
            "chunk_index": 0,
            "content": "Stable hashing helps retrieval consistency.",
            "citation_label": "sample.md#chunk-1",
            "document_id": uuid.uuid4(),
            "content_hash": "abc123",
            "mime_type": "text/markdown",
            "title": "sample.md",
            "source_file_id": uuid.uuid4(),
            "source_uri": "file:///tmp/sample.md",
            "embedding_model": "hashing-v1",
            "distance": 0.123,
        }
    ]
    session = FakeSession(rows)
    monkeypatch.setattr(
        "context_service.retrieval.vector_search.embed_query_text",
        lambda *_args, **_kwargs: type(
            "QueryEmbeddingStub",
            (),
            {
                "embedding_model": "hashing-v1",
                "dimensions": 256,
                "embedding_values": [0.25] * 256,
            },
        )(),
    )

    results = retrieve_similar_chunks(session, "stable hashing", limit=3)
    write_json_artifact(
        "retrieval",
        "retrieve_similar_chunks_maps_ranked_rows",
        payload={"query": "stable hashing", "results": [result.to_dict() for result in results]},
    )

    assert len(results) == 1
    assert results[0].citation_label == "sample.md#chunk-1"
    assert results[0].distance == 0.123
    assert session.statement is not None


def test_retrieve_similar_chunks_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="query_text cannot be empty"):
        retrieve_similar_chunks(FakeSession([]), "   ")


def test_retrieve_similar_chunks_rejects_incompatible_persisted_embedding_settings() -> None:
    with pytest.raises(ValueError, match="Persisted embeddings require 384 dimensions"):
        retrieve_similar_chunks(
            FakeSession([]),
            "stable hashing",
            settings=Settings(
                embedding_backend="hashing",
                embedding_dimensions=256,
                embedding_model_name="hashing-v1",
                embedding_query_prefix="",
            ),
        )
