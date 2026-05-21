from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from context_service.db.models import Entity
from context_service.schemas.entity_dictionary import EntityDictionaryEntry


class _HasMatchedEntities(Protocol):
    matched_entities: list[str]


def collect_entity_keys(items: Iterable[_HasMatchedEntities]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        for entity_key in item.matched_entities:
            normalized_key = entity_key.strip()
            if not normalized_key or normalized_key in seen:
                continue
            seen.add(normalized_key)
            ordered.append(normalized_key)
    return ordered


def build_entity_dictionary(
    session: Session,
    items: Iterable[_HasMatchedEntities],
) -> dict[str, EntityDictionaryEntry]:
    ordered_keys = collect_entity_keys(items)
    if not ordered_keys:
        return {}

    rows = session.execute(
        select(
            Entity.canonical_key,
            Entity.entity_type,
            Entity.display_name,
            Entity.description,
        ).where(Entity.canonical_key.in_(ordered_keys))
    ).mappings().all()

    entries_by_key = {
        row['canonical_key']: EntityDictionaryEntry(
            type=row['entity_type'],
            display_name=row['display_name'],
            description=row['description'],
        )
        for row in rows
    }
    return {
        entity_key: entries_by_key[entity_key]
        for entity_key in ordered_keys
        if entity_key in entries_by_key
    }
