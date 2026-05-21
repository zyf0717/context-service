from __future__ import annotations

from context_service.retrieval.entity_resolver import resolve_query_entities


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
    def __init__(self, rows_by_call):
        self._rows_by_call = list(rows_by_call)
        self.calls = 0

    def execute(self, _statement):
        rows = self._rows_by_call[self.calls]
        self.calls += 1
        return FakeExecuteResult(rows)



def _row(
    *,
    entity_id: str = '00000000-0000-0000-0000-000000000001',
    canonical_key: str = 'example_project',
    entity_type: str = 'project',
    display_name: str = 'EXAMPLE_PROJECT',
    alias_text: str = 'EXAMPLE_PROJECT',
    normalized_alias: str = 'example project',
) -> dict[str, str]:
    return {
        'entity_id': entity_id,
        'canonical_key': canonical_key,
        'entity_type': entity_type,
        'display_name': display_name,
        'alias_text': alias_text,
        'normalized_alias': normalized_alias,
    }



def test_resolve_query_entities_matches_priority_phrase_inside_longer_query() -> None:
    session = FakeSession([
        [],
        [_row()],
    ])

    resolved_entities, priority_scope_entities = resolve_query_entities(
        session,
        'EXAMPLE_PROJECT overview',
        priority_entity_types=['project'],
    )

    assert [entity.canonical_key for entity in resolved_entities] == ['example_project']
    assert [entity.canonical_key for entity in priority_scope_entities] == ['example_project']
    assert resolved_entities[0].entity_type == 'project'



def test_resolve_query_entities_dedupes_exact_and_priority_hits() -> None:
    session = FakeSession([
        [_row()],
        [_row()],
    ])

    resolved_entities, priority_scope_entities = resolve_query_entities(
        session,
        'EXAMPLE_PROJECT',
        priority_entity_types=['project'],
    )

    assert [entity.canonical_key for entity in resolved_entities] == ['example_project']
    assert [entity.canonical_key for entity in priority_scope_entities] == ['example_project']



def test_resolve_query_entities_returns_empty_when_no_alias_matches() -> None:
    session = FakeSession([
        [],
        [],
    ])

    resolved_entities, priority_scope_entities = resolve_query_entities(
        session,
        'generic overview',
        priority_entity_types=['project'],
    )

    assert resolved_entities == []
    assert priority_scope_entities == []
