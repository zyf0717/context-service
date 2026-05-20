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
    display_name: str
    matched_alias: str
    normalized_alias: str


def resolve_query_entities(session: Session, query_text: str) -> list[ResolvedEntity]:
    normalized_query = normalize_lookup_text(query_text)
    if not normalized_query:
        return []

    rows = session.execute(
        select(
            Entity.id.label("entity_id"),
            Entity.canonical_key,
            Entity.display_name,
            EntityAlias.alias_text,
            EntityAlias.normalized_alias,
        )
        .join(EntityAlias, EntityAlias.entity_id == Entity.id)
        .where(EntityAlias.normalized_alias == normalized_query)
    ).mappings().all()

    return [
        ResolvedEntity(
            entity_id=str(row["entity_id"]),
            canonical_key=row["canonical_key"],
            display_name=row["display_name"],
            matched_alias=row["alias_text"],
            normalized_alias=row["normalized_alias"],
        )
        for row in rows
    ]


def resolve_document_ids_for_entities(session: Session, entity_ids: list[str]) -> list[str]:
    if not entity_ids:
        return []

    from context_service.db.models import DocumentEntity

    rows = session.execute(
        select(DocumentEntity.document_id)
        .where(DocumentEntity.entity_id.in_(entity_ids))
        .distinct()
    ).all()
    return [str(row[0]) for row in rows]
