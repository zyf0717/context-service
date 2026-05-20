from __future__ import annotations

from context_service.retrieval.hybrid_search import fuse_hybrid_results
from context_service.retrieval.rank_fusion import bounded_entity_bonus
from context_service.retrieval.types import RetrievedChunk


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


def test_fuse_hybrid_results_combines_vector_lexical_and_entity_signals() -> None:
    fused = fuse_hybrid_results(
        vector_results=[_chunk(distance=0.1, embedding_model="hashing-v1", retrieval_legs=["vector"], vector_rank=1)],
        lexical_results=[_chunk(retrieval_legs=["lexical"], lexical_rank=1, matched_entities=["entity_one"])],
        entity_results=[_chunk(retrieval_legs=["entity"], entity_rank=1, matched_entities=["entity_one"])],
        entity_weights={"chunk-1": 2.0},
        matched_document_entities={"doc-1": ["entity_one"]},
        debug=True,
    )

    assert len(fused) == 1
    assert fused[0].retrieval_legs == ["vector", "lexical", "entity"]
    assert fused[0].matched_entities == ["entity_one"]
    assert fused[0].fusion_score is not None
    assert fused[0].debug is not None
    assert fused[0].debug["entity_weight"] == 2.0


def test_fuse_hybrid_results_propagates_document_entity_matches_to_vector_only_hits() -> None:
    fused = fuse_hybrid_results(
        vector_results=[_chunk(retrieval_legs=["vector"], vector_rank=1)],
        lexical_results=[],
        entity_results=[],
        entity_weights={},
        matched_document_entities={"doc-1": ["entity_one"]},
        debug=False,
    )

    assert len(fused) == 1
    assert fused[0].retrieval_legs == ["vector"]
    assert fused[0].matched_entities == ["entity_one"]


def test_bounded_entity_bonus_caps_signal() -> None:
    assert bounded_entity_bonus(0.5) == 0.05
    assert bounded_entity_bonus(10.0) == 0.25
