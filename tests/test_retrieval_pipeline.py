from __future__ import annotations

import pytest

from context_service.retrieval.entity_resolver import ResolvedEntity
from context_service.retrieval.pipeline import retrieve_chunks
from context_service.retrieval.types import RetrievalMode
from context_service.retrieval.types import RetrievedChunk


class _SessionStub:
    pass


def _chunk(**overrides) -> RetrievedChunk:
    payload = {
        "chunk_id": "chunk-1",
        "chunk_index": 0,
        "content": "body",
        "content_hash": "hash",
        "citation_label": "doc#chunk-1",
        "document_id": "doc-1",
        "mime_type": "text/markdown",
        "source_file_id": "source-1",
        "source_uri": "file:///tmp/doc.md",
        "title": "doc",
        "distance": None,
        "embedding_model": None,
        "retrieval_legs": [],
        "matched_entities": [],
        "vector_rank": None,
        "lexical_rank": None,
        "entity_rank": None,
        "fusion_score": None,
        "debug": None,
    }
    payload.update(overrides)
    return RetrievedChunk(**payload)


def _resolved_entity() -> ResolvedEntity:
    return ResolvedEntity(
        entity_id="00000000-0000-0000-0000-000000000001",
        canonical_key="entity_one",
        display_name="Entity One",
        matched_alias="entity one",
        normalized_alias="entity one",
    )


def test_retrieve_chunks_semantic_mode_skips_non_vector_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _SessionStub()

    monkeypatch.setattr(
        "context_service.retrieval.pipeline.retrieve_similar_chunks",
        lambda *_args, **_kwargs: [_chunk(retrieval_legs=["vector"], vector_rank=1)],
    )
    monkeypatch.setattr(
        "context_service.retrieval.pipeline.resolve_query_entities",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("semantic mode should skip entity resolution")),
    )
    monkeypatch.setattr(
        "context_service.retrieval.pipeline.lookup_document_entity_matches",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("semantic mode should skip document enrichment")),
    )
    monkeypatch.setattr(
        "context_service.retrieval.pipeline.retrieve_lexical_chunks",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("semantic mode should skip lexical retrieval")),
    )
    monkeypatch.setattr(
        "context_service.retrieval.pipeline.retrieve_entity_linked_chunks",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("semantic mode should skip entity candidates")),
    )

    results = retrieve_chunks(session, " stable query ", limit=1, mode=RetrievalMode.SEMANTIC)

    assert len(results) == 1
    assert results[0].retrieval_legs == ["vector"]
    assert results[0].matched_entities == []
    assert results[0].vector_rank == 1


def test_retrieve_chunks_lexical_mode_uses_shared_enrichment_without_fusion(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _SessionStub()
    resolved_entities = [_resolved_entity()]

    monkeypatch.setattr(
        "context_service.retrieval.pipeline.resolve_query_entities",
        lambda *_args, **_kwargs: resolved_entities,
    )
    monkeypatch.setattr(
        "context_service.retrieval.pipeline.lookup_document_entity_matches",
        lambda *_args, **_kwargs: ({"doc-1": ["entity_one"]}, {"doc-1": 2.0}),
    )
    monkeypatch.setattr(
        "context_service.retrieval.pipeline.retrieve_lexical_chunks",
        lambda *_args, **_kwargs: [_chunk(retrieval_legs=["lexical"], lexical_rank=1)],
    )
    monkeypatch.setattr(
        "context_service.retrieval.pipeline.retrieve_similar_chunks",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("lexical mode should skip vector retrieval")),
    )
    monkeypatch.setattr(
        "context_service.retrieval.pipeline.retrieve_entity_linked_chunks",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("lexical mode should skip entity candidates")),
    )

    results = retrieve_chunks(session, "entity one", limit=1, mode=RetrievalMode.LEXICAL)

    assert len(results) == 1
    assert results[0].retrieval_legs == ["lexical"]
    assert results[0].matched_entities == ["entity_one"]
    assert results[0].lexical_rank == 1
    assert results[0].fusion_score is None


def test_retrieve_chunks_hybrid_mode_combines_shared_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _SessionStub()
    resolved_entities = [_resolved_entity()]

    monkeypatch.setattr(
        "context_service.retrieval.pipeline.resolve_query_entities",
        lambda *_args, **_kwargs: resolved_entities,
    )
    monkeypatch.setattr(
        "context_service.retrieval.pipeline.lookup_document_entity_matches",
        lambda *_args, **_kwargs: ({"doc-1": ["entity_one"]}, {"doc-1": 2.0}),
    )
    monkeypatch.setattr(
        "context_service.retrieval.pipeline.retrieve_similar_chunks",
        lambda *_args, **_kwargs: [_chunk(retrieval_legs=["vector"], vector_rank=1, distance=0.1)],
    )
    monkeypatch.setattr(
        "context_service.retrieval.pipeline.retrieve_lexical_chunks",
        lambda *_args, **_kwargs: [_chunk(retrieval_legs=["lexical"], lexical_rank=1)],
    )
    monkeypatch.setattr(
        "context_service.retrieval.pipeline.retrieve_entity_linked_chunks",
        lambda *_args, **_kwargs: (
            [_chunk(retrieval_legs=["entity"], entity_rank=1, matched_entities=["entity_one"])],
            {"chunk-1": 2.0},
        ),
    )

    results = retrieve_chunks(session, "entity one", limit=1, mode=RetrievalMode.HYBRID, debug=True)

    assert len(results) == 1
    assert results[0].retrieval_legs == ["vector", "lexical", "entity"]
    assert results[0].matched_entities == ["entity_one"]
    assert results[0].fusion_score is not None
    assert results[0].debug is not None
    assert results[0].debug["entity_weight"] == 2.0


def test_retrieve_chunks_rejects_empty_query_at_pipeline_boundary() -> None:
    with pytest.raises(ValueError, match="query_text cannot be empty"):
        retrieve_chunks(_SessionStub(), "   ")


def test_retrieve_chunks_rejects_invalid_limit_at_pipeline_boundary() -> None:
    with pytest.raises(ValueError, match="limit must be greater than zero"):
        retrieve_chunks(_SessionStub(), "query", limit=0)
