from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import select
from sqlalchemy.orm import Session

from context_service.db.models import Entity
from context_service.db.models import EntityAlias
from context_service.normalization import normalize_lookup_text

if TYPE_CHECKING:
    import uuid


@dataclass(frozen=True, slots=True)
class ResolvedEntity:
    entity_id: str
    canonical_key: str
    entity_type: str
    display_name: str
    matched_alias: str
    normalized_alias: str



def resolve_query_entities(
    session: Session,
    query_text: str,
    *,
    priority_entity_types: list[str] | None = None,
    priority_match_mode: str = 'phrase_boundary',
) -> tuple[list[ResolvedEntity], list[ResolvedEntity]]:
    normalized_query = normalize_lookup_text(query_text)
    if not normalized_query:
        return [], []

    exact_matches = _load_entities_for_aliases(session, [normalized_query])
    priority_matches: list[ResolvedEntity] = []
    normalized_priority_types = _normalize_priority_entity_types(priority_entity_types)
    if normalized_priority_types:
        priority_matches = _resolve_priority_phrase_matches(
            session,
            normalized_query,
            priority_entity_types=normalized_priority_types,
            priority_match_mode=priority_match_mode,
        )

    return (
        _dedupe_resolved_entities(exact_matches, priority_matches),
        _dedupe_resolved_entities(priority_matches),
    )



def resolve_document_ids_for_entities(session: Session, entity_ids: list[str]) -> list[str]:
    if not entity_ids:
        return []

    from context_service.db.models import DocumentEntity

    rows = session.execute(
        select(DocumentEntity.document_id)
        .where(DocumentEntity.entity_id.in_(entity_ids))
        .distinct()
    ).all()
    return sorted({str(row[0]) for row in rows})



def _resolve_priority_phrase_matches(
    session: Session,
    normalized_query: str,
    *,
    priority_entity_types: list[str],
    priority_match_mode: str,
) -> list[ResolvedEntity]:
    if priority_match_mode != 'phrase_boundary':
        raise ValueError(f'Unsupported priority match mode: {priority_match_mode}')
    alias_candidates = _generate_query_alias_candidates(normalized_query)
    return _load_entities_for_aliases(
        session,
        alias_candidates,
        entity_types=priority_entity_types,
    )



def _generate_query_alias_candidates(normalized_query: str) -> list[str]:
    tokens = normalized_query.split()
    candidates: list[str] = []
    seen: set[str] = set()

    for span_length in range(len(tokens), 0, -1):
        for start in range(0, len(tokens) - span_length + 1):
            candidate = ' '.join(tokens[start : start + span_length]).strip()
            if not candidate or candidate in seen:
                continue
            seen.add(candidate)
            candidates.append(candidate)

    return candidates



def _load_entities_for_aliases(
    session: Session,
    normalized_aliases: list[str],
    *,
    entity_types: list[str] | None = None,
) -> list[ResolvedEntity]:
    if not normalized_aliases:
        return []

    statement = (
        select(
            Entity.id.label('entity_id'),
            Entity.canonical_key,
            Entity.entity_type,
            Entity.display_name,
            EntityAlias.alias_text,
            EntityAlias.normalized_alias,
        )
        .join(EntityAlias, EntityAlias.entity_id == Entity.id)
        .where(EntityAlias.normalized_alias.in_(normalized_aliases))
    )
    if entity_types:
        statement = statement.where(Entity.entity_type.in_(entity_types))

    rows = session.execute(statement).mappings().all()
    alias_order = {alias: index for index, alias in enumerate(normalized_aliases)}
    sorted_rows = sorted(
        rows,
        key=lambda row: (
            alias_order.get(row['normalized_alias'], len(alias_order)),
            row['canonical_key'],
            row['alias_text'],
        ),
    )
    return [
        ResolvedEntity(
            entity_id=str(row['entity_id']),
            canonical_key=row['canonical_key'],
            entity_type=row['entity_type'],
            display_name=row['display_name'],
            matched_alias=row['alias_text'],
            normalized_alias=row['normalized_alias'],
        )
        for row in sorted_rows
    ]



def _dedupe_resolved_entities(*groups: list[ResolvedEntity]) -> list[ResolvedEntity]:
    ordered: list[ResolvedEntity] = []
    seen_entity_ids: set[str] = set()

    for group in groups:
        for entity in group:
            if entity.entity_id in seen_entity_ids:
                continue
            seen_entity_ids.add(entity.entity_id)
            ordered.append(entity)

    return ordered



def _normalize_priority_entity_types(priority_entity_types: list[str] | None) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for value in priority_entity_types or []:
        entity_type = value.strip().lower()
        if not entity_type or entity_type in seen:
            continue
        seen.add(entity_type)
        normalized.append(entity_type)
    return normalized
