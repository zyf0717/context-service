from __future__ import annotations

from contextlib import contextmanager

from fastapi.testclient import TestClient

from context_service.api.main import create_app
from context_service.config.settings import Settings
from context_service.rag.context_builder import build_rag_context_response
from context_service.rag.context_builder import resolve_rag_context_filters
from context_service.retrieval.types import RetrievalMode
from context_service.retrieval.types import RetrievedChunk
from context_service.schemas.entity_dictionary import EntityDictionaryEntry
from context_service.schemas.rag_context import RagContextFilters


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

    def execute(self, _statement):
        return FakeExecuteResult(self.rows)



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



def test_build_rag_context_response_formats_context_and_grounded_message() -> None:
    response = build_rag_context_response(
        query='What changed?',
        mode=RetrievalMode.HYBRID,
        retrieval_limit=8,
        results=[
            _chunk(
                chunk_id='chunk-a',
                citation_label='doc-a#chunk-1',
                document_id='doc-a',
                source_uri='file:///tmp/doc-a.md',
                content=' First   line\n\n\nSecond    line ',
                retrieval_legs=['vector', 'lexical'],
                matched_entities=['alpha'],
                fusion_score=0.18,
                distance=0.12,
            ),
            _chunk(
                chunk_id='chunk-b',
                citation_label='doc-b#chunk-1',
                document_id='doc-b',
                source_uri='file:///tmp/doc-b.md',
                content='Third line',
                retrieval_legs=['entity'],
                matched_entities=[],
                fusion_score=0.11,
            ),
        ],
        filters=RagContextFilters(
            max_chunks=6,
            max_chunks_per_document=2,
            max_chars_per_chunk=700,
            max_total_chars=3500,
            dedupe_by_document=False,
            require_entity_match=False,
            required_retrieval_legs=[],
            allowed_mime_types=[],
            excluded_source_uri_prefixes=[],
        ),
        include_matched_entities=True,
        include_source_uri=True,
    )

    assert [block.chunk_id for block in response.context_blocks] == ['chunk-a', 'chunk-b']
    assert response.context_blocks[0].content == 'First line\n\nSecond line'
    assert response.citations == ['doc-a#chunk-1', 'doc-b#chunk-1']
    assert response.matched_entities == ['alpha']
    assert 'Source: doc-a#chunk-1' in response.context_text
    assert 'Relevant to: alpha' in response.context_text
    assert 'Excerpt:' in response.context_text
    assert response.grounded_user_message.startswith('[Retrieved reference excerpts]')
    assert '[Current user question]\nWhat changed?' in response.grounded_user_message



def test_build_rag_context_response_prepends_entity_dictionary_once() -> None:
    response = build_rag_context_response(
        query='What changed?',
        mode=RetrievalMode.HYBRID,
        retrieval_limit=8,
        results=[
            _chunk(
                chunk_id='chunk-a',
                citation_label='doc-a#chunk-1',
                document_id='doc-a',
                source_uri='file:///tmp/doc-a.md',
                content='First line',
                matched_entities=['alpha', 'beta'],
            ),
            _chunk(
                chunk_id='chunk-b',
                citation_label='doc-b#chunk-1',
                document_id='doc-b',
                source_uri='file:///tmp/doc-b.md',
                content='Second line',
                matched_entities=['alpha'],
            ),
        ],
        filters=RagContextFilters(max_chunks=6, dedupe_by_document=False),
        include_matched_entities=True,
        include_source_uri=False,
        entity_dictionary={
            'alpha': EntityDictionaryEntry(
                type='project',
                display_name='Alpha Project',
                description='Primary alpha entity.',
            ),
            'beta': EntityDictionaryEntry(
                type='team',
                display_name='Beta Team',
                description=None,
            ),
        },
    )

    assert response.context_text.startswith(
        'Entity dictionary:\n'
        'alpha: type=project; display_name=Alpha Project; description=Primary alpha entity.\n'
        'beta: type=team; display_name=Beta Team\n\n'
        'Source: doc-a#chunk-1'
    )
    assert response.context_text.count('alpha: type=project; display_name=Alpha Project; description=Primary alpha entity.') == 1
    assert response.grounded_user_message.startswith('[Retrieved reference excerpts]\n\nEntity dictionary:')



def test_build_rag_context_response_returns_query_when_no_chunks_survive() -> None:
    response = build_rag_context_response(
        query='Need exact answer',
        mode=RetrievalMode.HYBRID,
        retrieval_limit=8,
        results=[_chunk(mime_type='text/markdown', matched_entities=[])],
        filters=RagContextFilters(
            require_entity_match=True,
            allowed_mime_types=['text/plain'],
        ),
        include_matched_entities=True,
        include_source_uri=True,
    )

    assert response.context_blocks == []
    assert response.context_text == ''
    assert response.grounded_user_message == 'Need exact answer'
    assert response.citations == []
    assert response.matched_entities == []



def test_build_rag_context_response_enforces_caps_deterministically() -> None:
    response = build_rag_context_response(
        query='summarize',
        mode=RetrievalMode.HYBRID,
        retrieval_limit=8,
        results=[
            _chunk(
                chunk_id='chunk-a',
                document_id='doc-a',
                content='ABCDEFGHIJKL',
                citation_label='doc-a#chunk-1',
            ),
            _chunk(
                chunk_id='chunk-b',
                document_id='doc-a',
                content='MNOPQRSTUV',
                citation_label='doc-a#chunk-2',
            ),
            _chunk(
                chunk_id='chunk-c',
                document_id='doc-b',
                content='WXYZ',
                citation_label='doc-b#chunk-1',
            ),
        ],
        filters=RagContextFilters(
            max_chunks=2,
            max_chunks_per_document=1,
            max_chars_per_chunk=8,
            max_total_chars=10,
            dedupe_by_document=False,
        ),
        include_matched_entities=True,
        include_source_uri=False,
    )

    assert [block.chunk_id for block in response.context_blocks] == ['chunk-a', 'chunk-c']
    assert response.context_blocks[0].content == 'ABCDE...'
    assert response.context_blocks[1].content == 'WX'
    assert response.truncated is True



def test_build_rag_context_response_applies_leg_and_score_filters() -> None:
    response = build_rag_context_response(
        query='entity search',
        mode=RetrievalMode.HYBRID,
        retrieval_limit=8,
        results=[
            _chunk(
                chunk_id='chunk-a',
                retrieval_legs=['vector', 'lexical'],
                matched_entities=['alpha'],
                fusion_score=0.10,
                distance=0.20,
            ),
            _chunk(
                chunk_id='chunk-b',
                retrieval_legs=['vector'],
                matched_entities=['alpha'],
                fusion_score=0.20,
                distance=0.10,
            ),
            _chunk(
                chunk_id='chunk-c',
                retrieval_legs=['vector', 'lexical'],
                matched_entities=['beta'],
                fusion_score=0.30,
                distance=None,
            ),
        ],
        filters=RagContextFilters(
            required_retrieval_legs=['vector', 'lexical'],
            require_entity_match=True,
            min_fusion_score=0.05,
            max_distance=0.25,
        ),
        include_matched_entities=True,
        include_source_uri=False,
    )

    assert [block.chunk_id for block in response.context_blocks] == ['chunk-a']



def test_retrieve_context_endpoint_uses_defaults_and_request_filter_overrides(monkeypatch) -> None:
    custom_settings = Settings(
        rag_default_mode=RetrievalMode.LEXICAL,
        rag_default_limit=4,
        rag_context_max_chunks=1,
        rag_context_max_chunks_per_document=1,
        rag_context_max_chars_per_chunk=100,
        rag_context_max_total_chars=1000,
        rag_context_dedupe_by_document=True,
        _env_file=None,
    )
    captured: dict[str, object] = {}

    monkeypatch.setattr('context_service.api.main.verify_embedding_runtime', lambda *_: {'warnings': []})
    monkeypatch.setattr('context_service.api.main.get_settings', lambda: custom_settings)
    monkeypatch.setattr('context_service.api.router.get_settings', lambda: custom_settings)

    @contextmanager
    def fake_session_scope():
        yield object()

    def fake_retrieve_chunks(*_args, **kwargs):
        captured['limit'] = kwargs['limit']
        captured['mode'] = kwargs['mode']
        return [
            _chunk(
                chunk_id='chunk-a',
                document_id='doc-a',
                citation_label='doc-a#chunk-1',
                content='first',
            ),
            _chunk(
                chunk_id='chunk-b',
                document_id='doc-a',
                citation_label='doc-a#chunk-2',
                content='second',
            ),
        ]

    monkeypatch.setattr('context_service.api.router.session_scope', fake_session_scope)
    monkeypatch.setattr('context_service.api.router.retrieve_chunks', fake_retrieve_chunks)

    with TestClient(create_app(enable_db_lifecycle=False)) as client:
        response = client.post(
            '/api/retrieve/context',
            json={
                'query': 'stable retrieval',
                'filters': {
                    'max_chunks': 2,
                    'max_chunks_per_document': 2,
                    'dedupe_by_document': False,
                },
            },
        )

    payload = response.json()
    assert response.status_code == 200
    assert captured == {'limit': 4, 'mode': RetrievalMode.LEXICAL}
    assert payload['mode'] == RetrievalMode.LEXICAL
    assert payload['retrieval_limit'] == 4
    assert len(payload['context_blocks']) == 2
    assert payload['applied_filters']['max_chunks'] == 2
    assert payload['applied_filters']['dedupe_by_document'] is False



def test_retrieve_context_endpoint_entity_dictionary_uses_kept_blocks(monkeypatch) -> None:
    custom_settings = Settings(
        rag_default_mode=RetrievalMode.HYBRID,
        rag_default_limit=4,
        rag_context_max_chunks=6,
        rag_context_max_chunks_per_document=2,
        rag_context_max_chars_per_chunk=100,
        rag_context_max_total_chars=1000,
        rag_context_dedupe_by_document=False,
        _env_file=None,
    )
    session = FakeSession(
        [
            {
                'canonical_key': 'alpha',
                'entity_type': 'project',
                'display_name': 'Alpha Project',
                'description': 'Primary alpha entity.',
            },
            {
                'canonical_key': 'beta',
                'entity_type': 'team',
                'display_name': 'Beta Team',
                'description': 'Secondary beta entity.',
            },
        ]
    )

    monkeypatch.setattr('context_service.api.main.verify_embedding_runtime', lambda *_: {'warnings': []})
    monkeypatch.setattr('context_service.api.main.get_settings', lambda: custom_settings)
    monkeypatch.setattr('context_service.api.router.get_settings', lambda: custom_settings)

    @contextmanager
    def fake_session_scope():
        yield session

    monkeypatch.setattr('context_service.api.router.session_scope', fake_session_scope)
    monkeypatch.setattr(
        'context_service.api.router.retrieve_chunks',
        lambda *_args, **_kwargs: [
            _chunk(
                chunk_id='chunk-a',
                document_id='doc-a',
                citation_label='doc-a#chunk-1',
                content='first',
                matched_entities=['alpha'],
            ),
            _chunk(
                chunk_id='chunk-b',
                document_id='doc-b',
                citation_label='doc-b#chunk-1',
                content='second',
                matched_entities=['beta'],
            ),
        ],
    )

    with TestClient(create_app(enable_db_lifecycle=False)) as client:
        response = client.post(
            '/api/retrieve/context',
            json={
                'query': 'stable retrieval',
                'filters': {
                    'max_chunks': 1,
                    'max_chunks_per_document': 2,
                    'dedupe_by_document': False,
                },
            },
        )

    payload = response.json()
    assert response.status_code == 200
    assert payload['matched_entities'] == ['alpha']
    assert payload['context_text'].startswith(
        'Entity dictionary:\n'
        'alpha: type=project; display_name=Alpha Project; description=Primary alpha entity.\n\n'
        'Source: doc-a#chunk-1'
    )
    assert 'beta: type=team; display_name=Beta Team; description=Secondary beta entity.' not in payload['context_text']



def test_resolve_rag_context_filters_uses_settings_defaults() -> None:
    settings = Settings(
        rag_context_max_chunks=3,
        rag_context_max_chunks_per_document=1,
        rag_context_allowed_mime_types=['text/markdown'],
        rag_context_required_retrieval_legs=['vector'],
        _env_file=None,
    )

    filters = resolve_rag_context_filters(None, settings)

    assert filters.max_chunks == 3
    assert filters.max_chunks_per_document == 1
    assert filters.allowed_mime_types == ['text/markdown']
    assert filters.required_retrieval_legs == ['vector']
