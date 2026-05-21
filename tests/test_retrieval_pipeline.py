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
        'chunk_id': 'chunk-1',
        'chunk_index': 0,
        'content': 'body',
        'content_hash': 'hash',
        'citation_label': 'doc#chunk-1',
        'document_id': 'doc-1',
        'mime_type': 'text/markdown',
        'source_file_id': 'source-1',
        'source_uri': 'file:///tmp/doc.md',
        'title': 'doc',
        'distance': None,
        'embedding_model': None,
        'retrieval_legs': [],
        'matched_entities': [],
        'vector_rank': None,
        'lexical_rank': None,
        'entity_rank': None,
        'fusion_score': None,
        'debug': None,
    }
    payload.update(overrides)
    return RetrievedChunk(**payload)



def _resolved_entity(*, entity_type: str = 'project', canonical_key: str = 'entity_one') -> ResolvedEntity:
    return ResolvedEntity(
        entity_id='00000000-0000-0000-0000-000000000001',
        canonical_key=canonical_key,
        entity_type=entity_type,
        display_name='Entity One',
        matched_alias='entity one',
        normalized_alias='entity one',
    )



def test_retrieve_chunks_semantic_mode_keeps_unscoped_behavior_when_no_entities_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SessionStub()
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        'context_service.retrieval.pipeline.resolve_query_entities',
        lambda *_args, **_kwargs: ([], []),
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.lookup_document_entity_matches',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('no-entity query should skip enrichment lookup')),
    )

    def fake_vector(*_args, **kwargs):
        captured['document_ids'] = kwargs['document_ids']
        return [_chunk(retrieval_legs=['vector'], vector_rank=1)]

    monkeypatch.setattr('context_service.retrieval.pipeline.retrieve_similar_chunks', fake_vector)
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.retrieve_lexical_chunks',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('semantic mode should skip lexical retrieval')),
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.retrieve_entity_linked_chunks',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('semantic mode should skip entity candidates')),
    )

    results = retrieve_chunks(session, 'stable query', limit=1, mode=RetrievalMode.SEMANTIC)

    assert len(results) == 1
    assert results[0].retrieval_legs == ['vector']
    assert results[0].matched_entities == []
    assert captured['document_ids'] is None



def test_retrieve_chunks_semantic_mode_scopes_vector_when_priority_entity_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SessionStub()
    resolved_entities = [_resolved_entity(entity_type='project')]
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        'context_service.retrieval.pipeline.resolve_query_entities',
        lambda *_args, **_kwargs: (resolved_entities, resolved_entities),
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.resolve_document_ids_for_entities',
        lambda *_args, **_kwargs: ['doc-1'],
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.lookup_document_entity_matches',
        lambda *_args, **_kwargs: ({'doc-1': ['entity_one']}, {'doc-1': 2.0}),
    )

    def fake_vector(*_args, **kwargs):
        captured['document_ids'] = kwargs['document_ids']
        return [_chunk(document_id='doc-1', retrieval_legs=['vector'], vector_rank=1)]

    monkeypatch.setattr('context_service.retrieval.pipeline.retrieve_similar_chunks', fake_vector)
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.retrieve_lexical_chunks',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('semantic mode should skip lexical retrieval')),
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.retrieve_entity_linked_chunks',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('semantic mode should skip entity candidates')),
    )

    results = retrieve_chunks(session, 'EXAMPLE_PROJECT overview', limit=1, mode=RetrievalMode.SEMANTIC)

    assert captured['document_ids'] == ['doc-1']
    assert results[0].matched_entities == ['entity_one']



def test_retrieve_chunks_lexical_mode_preserves_legacy_entity_scoping_without_priority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SessionStub()
    resolved_entities = [_resolved_entity(entity_type='team')]
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        'context_service.retrieval.pipeline.resolve_query_entities',
        lambda *_args, **_kwargs: (resolved_entities, []),
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.lookup_document_entity_matches',
        lambda *_args, **_kwargs: ({'doc-1': ['entity_one']}, {'doc-1': 2.0}),
    )

    def fake_lexical(*_args, **kwargs):
        captured['document_ids'] = kwargs['document_ids']
        return [_chunk(document_id='doc-1', retrieval_legs=['lexical'], lexical_rank=1)]

    monkeypatch.setattr('context_service.retrieval.pipeline.retrieve_lexical_chunks', fake_lexical)
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.retrieve_similar_chunks',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('lexical mode should skip vector retrieval')),
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.retrieve_entity_linked_chunks',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('lexical mode should skip entity candidates')),
    )

    results = retrieve_chunks(session, 'entity one', limit=1, mode=RetrievalMode.LEXICAL)

    assert captured['document_ids'] == ['doc-1']
    assert results[0].retrieval_legs == ['lexical']
    assert results[0].matched_entities == ['entity_one']
    assert results[0].fusion_score is None



def test_retrieve_chunks_hybrid_mode_scopes_all_candidate_sets_for_priority_entities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SessionStub()
    resolved_entities = [_resolved_entity(entity_type='project')]
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        'context_service.retrieval.pipeline.resolve_query_entities',
        lambda *_args, **_kwargs: (resolved_entities, resolved_entities),
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.resolve_document_ids_for_entities',
        lambda *_args, **_kwargs: ['doc-1'],
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.lookup_document_entity_matches',
        lambda *_args, **_kwargs: (
            {'doc-1': ['entity_one'], 'doc-2': ['entity_one']},
            {'doc-1': 2.0, 'doc-2': 1.0},
        ),
    )

    def fake_vector(*_args, **kwargs):
        captured['vector_document_ids'] = kwargs['document_ids']
        return [_chunk(chunk_id='chunk-1', document_id='doc-1', retrieval_legs=['vector'], vector_rank=1, distance=0.1)]

    def fake_lexical(*_args, **kwargs):
        captured['lexical_document_ids'] = kwargs['document_ids']
        return [_chunk(chunk_id='chunk-1', document_id='doc-1', retrieval_legs=['lexical'], lexical_rank=1, matched_entities=['entity_one'])]

    def fake_entity(*_args, **kwargs):
        captured['entity_document_scores'] = kwargs['document_scores']
        return (
            [_chunk(chunk_id='chunk-1', document_id='doc-1', retrieval_legs=['entity'], entity_rank=1, matched_entities=['entity_one'])],
            {'chunk-1': 2.0},
        )

    monkeypatch.setattr('context_service.retrieval.pipeline.retrieve_similar_chunks', fake_vector)
    monkeypatch.setattr('context_service.retrieval.pipeline.retrieve_lexical_chunks', fake_lexical)
    monkeypatch.setattr('context_service.retrieval.pipeline.retrieve_entity_linked_chunks', fake_entity)

    results = retrieve_chunks(session, 'EXAMPLE_PROJECT overview', limit=1, mode=RetrievalMode.HYBRID, debug=True)

    assert captured['vector_document_ids'] == ['doc-1']
    assert captured['lexical_document_ids'] == ['doc-1']
    assert captured['entity_document_scores'] == {'doc-1': 2.0}
    assert results[0].retrieval_legs == ['vector', 'lexical', 'entity']
    assert results[0].matched_entities == ['entity_one']
    assert results[0].debug is not None



def test_retrieve_chunks_returns_empty_when_priority_scope_has_no_linked_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SessionStub()
    resolved_entities = [_resolved_entity(entity_type='project')]

    monkeypatch.setattr(
        'context_service.retrieval.pipeline.resolve_query_entities',
        lambda *_args, **_kwargs: (resolved_entities, resolved_entities),
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.resolve_document_ids_for_entities',
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.retrieve_similar_chunks',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('empty scope should skip vector retrieval')),
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.retrieve_lexical_chunks',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('empty scope should skip lexical retrieval')),
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.retrieve_entity_linked_chunks',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('empty scope should skip entity candidates')),
    )

    results = retrieve_chunks(session, 'EXAMPLE_PROJECT overview', limit=3, mode=RetrievalMode.HYBRID)

    assert results == []



def test_retrieve_chunks_hybrid_mode_keeps_unscoped_behavior_when_no_entities_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _SessionStub()
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        'context_service.retrieval.pipeline.resolve_query_entities',
        lambda *_args, **_kwargs: ([], []),
    )
    monkeypatch.setattr(
        'context_service.retrieval.pipeline.lookup_document_entity_matches',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('no-entity query should skip enrichment lookup')),
    )

    def fake_vector(*_args, **kwargs):
        captured['vector_document_ids'] = kwargs['document_ids']
        return [_chunk(chunk_id='chunk-1', retrieval_legs=['vector'], vector_rank=1, distance=0.1)]

    def fake_lexical(*_args, **kwargs):
        captured['lexical_document_ids'] = kwargs['document_ids']
        return [_chunk(chunk_id='chunk-1', retrieval_legs=['lexical'], lexical_rank=1)]

    def fake_entity(*_args, **kwargs):
        captured['entity_document_scores'] = kwargs['document_scores']
        return [], {}

    monkeypatch.setattr('context_service.retrieval.pipeline.retrieve_similar_chunks', fake_vector)
    monkeypatch.setattr('context_service.retrieval.pipeline.retrieve_lexical_chunks', fake_lexical)
    monkeypatch.setattr('context_service.retrieval.pipeline.retrieve_entity_linked_chunks', fake_entity)

    results = retrieve_chunks(session, 'generic overview', limit=1, mode=RetrievalMode.HYBRID)

    assert captured['vector_document_ids'] is None
    assert captured['lexical_document_ids'] is None
    assert captured['entity_document_scores'] == {}
    assert results[0].retrieval_legs == ['vector', 'lexical']



def test_retrieve_chunks_rejects_empty_query_at_pipeline_boundary() -> None:
    with pytest.raises(ValueError, match='query_text cannot be empty'):
        retrieve_chunks(_SessionStub(), '   ')



def test_retrieve_chunks_rejects_invalid_limit_at_pipeline_boundary() -> None:
    with pytest.raises(ValueError, match='limit must be greater than zero'):
        retrieve_chunks(_SessionStub(), 'query', limit=0)
