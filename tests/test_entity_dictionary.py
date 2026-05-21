from __future__ import annotations

from dataclasses import dataclass

from context_service.retrieval.entity_dictionary import build_entity_dictionary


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


@dataclass(slots=True)
class MatchCarrier:
    matched_entities: list[str]


def test_build_entity_dictionary_deduplicates_and_preserves_first_seen_order() -> None:
    session = FakeSession(
        [
            {
                'canonical_key': 'beta',
                'entity_type': 'team',
                'display_name': 'Beta Team',
                'description': None,
            },
            {
                'canonical_key': 'alpha',
                'entity_type': 'project',
                'display_name': 'Alpha Project',
                'description': 'Primary alpha entity.',
            },
        ]
    )

    entity_dictionary = build_entity_dictionary(
        session,
        [
            MatchCarrier(matched_entities=['alpha', 'beta']),
            MatchCarrier(matched_entities=['beta', 'alpha', 'alpha']),
        ],
    )

    assert list(entity_dictionary) == ['alpha', 'beta']
    assert entity_dictionary['alpha'].type == 'project'
    assert entity_dictionary['alpha'].display_name == 'Alpha Project'
    assert entity_dictionary['alpha'].description == 'Primary alpha entity.'
    assert entity_dictionary['beta'].type == 'team'
    assert entity_dictionary['beta'].description is None
    assert session.statement is not None



def test_build_entity_dictionary_skips_missing_rows() -> None:
    session = FakeSession(
        [
            {
                'canonical_key': 'alpha',
                'entity_type': 'project',
                'display_name': 'Alpha Project',
                'description': 'Primary alpha entity.',
            }
        ]
    )

    entity_dictionary = build_entity_dictionary(
        session,
        [MatchCarrier(matched_entities=['alpha', 'missing'])],
    )

    assert list(entity_dictionary) == ['alpha']
