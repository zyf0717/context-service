from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
import uuid

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from context_service.db.models import Document
from context_service.db.models import DocumentEntity
from context_service.db.models import Entity
from context_service.db.models import EntityAlias
from context_service.db.models import SourceFile
from context_service.normalization import normalize_entity_key
from context_service.normalization import normalize_lookup_text
from context_service.schemas.entities import EntityManifest

if TYPE_CHECKING:
    from context_service.schemas.entities import EntityManifestDocumentLink
    from context_service.schemas.entities import EntityManifestEntity

MATCH_MODE_EXACT = "exact"
MANIFEST_SOURCE = "manifest"
DEFAULT_ALIAS_PRIORITY = 100
ALLOWED_RELATION_TYPES = {"primary", "related", "about"}


@dataclass(frozen=True, slots=True)
class EntityManifestIngestionResult:
    manifest_path: str
    entity_count: int
    alias_count: int
    document_link_count: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_entity_manifest(path: str | Path) -> EntityManifest:
    manifest_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    return EntityManifest.model_validate(payload)


def validate_manifest_alias_collisions(manifest: EntityManifest) -> None:
    owners: dict[str, str] = {}
    for entity in manifest.entities:
        canonical_key = normalize_entity_key(entity.key)
        normalized_aliases = _normalized_alias_map(entity)
        for normalized_alias in normalized_aliases:
            owner = owners.get(normalized_alias)
            if owner is None:
                owners[normalized_alias] = canonical_key
                continue
            if owner != canonical_key:
                raise ValueError(
                    f"Alias collision: normalized alias {normalized_alias!r} maps to both {owner!r} and {canonical_key!r}."
                )


def ingest_entity_manifest(session: Session, path: str | Path) -> EntityManifestIngestionResult:
    manifest = load_entity_manifest(path)
    validate_manifest_alias_collisions(manifest)
    return ingest_entity_manifest_model(session, manifest, manifest_path=str(Path(path).expanduser().resolve()))


def ingest_entity_manifest_model(
    session: Session,
    manifest: EntityManifest,
    *,
    manifest_path: str = "<memory>",
) -> EntityManifestIngestionResult:
    entity_count = 0
    alias_count = 0
    document_link_count = 0

    for entity in manifest.entities:
        persisted_entity = _upsert_entity(session, entity)
        entity_count += 1
        alias_count += _upsert_entity_aliases(session, persisted_entity, entity)

    for document_link in manifest.document_links:
        document_link_count += _upsert_document_link_group(session, document_link)

    return EntityManifestIngestionResult(
        manifest_path=manifest_path,
        entity_count=entity_count,
        alias_count=alias_count,
        document_link_count=document_link_count,
    )


def _upsert_entity(session: Session, manifest_entity: EntityManifestEntity) -> Entity:
    canonical_key = normalize_entity_key(manifest_entity.key)
    entity = session.scalar(select(Entity).where(Entity.canonical_key == canonical_key))
    if entity is None:
        entity = Entity(
            entity_type=manifest_entity.type.strip(),
            canonical_key=canonical_key,
            display_name=manifest_entity.display_name.strip(),
            description=manifest_entity.description.strip() if manifest_entity.description else None,
            entity_metadata={},
        )
        session.add(entity)
        session.flush()
        return entity

    entity.entity_type = manifest_entity.type.strip()
    entity.display_name = manifest_entity.display_name.strip()
    entity.description = manifest_entity.description.strip() if manifest_entity.description else None
    return entity


def _upsert_entity_aliases(session: Session, entity: Entity, manifest_entity: EntityManifestEntity) -> int:
    alias_count = 0
    for normalized_alias, alias_text in _normalized_alias_map(manifest_entity).items():
        existing_alias = session.scalar(select(EntityAlias).where(EntityAlias.normalized_alias == normalized_alias))
        if existing_alias is not None and existing_alias.entity_id != entity.id:
            raise ValueError(
                f"Alias collision: normalized alias {normalized_alias!r} is already assigned to another entity."
            )
        if existing_alias is None:
            existing_alias = EntityAlias(
                entity_id=entity.id,
                alias_text=alias_text,
                normalized_alias=normalized_alias,
                match_mode=MATCH_MODE_EXACT,
                priority=DEFAULT_ALIAS_PRIORITY,
                source=MANIFEST_SOURCE,
            )
            session.add(existing_alias)
        else:
            existing_alias.alias_text = alias_text
            existing_alias.match_mode = MATCH_MODE_EXACT
            existing_alias.priority = DEFAULT_ALIAS_PRIORITY
            existing_alias.source = MANIFEST_SOURCE
        alias_count += 1
    return alias_count


def _normalized_alias_map(manifest_entity: EntityManifestEntity) -> dict[str, str]:
    aliases: dict[str, str] = {}
    alias_candidates = [manifest_entity.key, manifest_entity.display_name, *manifest_entity.aliases]
    for alias_text in alias_candidates:
        normalized_alias = normalize_lookup_text(alias_text)
        if not normalized_alias:
            continue
        aliases.setdefault(normalized_alias, alias_text.strip())
    return aliases


def _upsert_document_link_group(session: Session, document_link: EntityManifestDocumentLink) -> int:
    document = _resolve_document_by_source_uri(session, document_link.source_uri)
    if document is None:
        raise ValueError(f"Document not found for source_uri {document_link.source_uri!r}.")

    link_count = 0
    for link in document_link.entities:
        relation_type = link.relation_type.strip().lower()
        if relation_type not in ALLOWED_RELATION_TYPES:
            raise ValueError(
                f"Unsupported relation_type {link.relation_type!r}. Allowed values: {sorted(ALLOWED_RELATION_TYPES)!r}."
            )
        entity = session.scalar(select(Entity).where(Entity.canonical_key == normalize_entity_key(link.key)))
        if entity is None:
            raise ValueError(f"Entity not found for key {link.key!r}.")

        existing_link = session.scalar(
            select(DocumentEntity).where(
                DocumentEntity.document_id == document.id,
                DocumentEntity.entity_id == entity.id,
                DocumentEntity.relation_type == relation_type,
            )
        )
        if existing_link is None:
            existing_link = DocumentEntity(
                document_id=document.id,
                entity_id=entity.id,
                relation_type=relation_type,
                weight=link.weight,
                source=MANIFEST_SOURCE,
            )
            session.add(existing_link)
        else:
            existing_link.weight = link.weight
            existing_link.source = MANIFEST_SOURCE
        link_count += 1
    return link_count


def _resolve_document_by_source_uri(session: Session, source_uri: str) -> Document | None:
    return session.scalar(
        select(Document)
        .join(SourceFile, SourceFile.id == Document.source_file_id)
        .where(SourceFile.source_uri == source_uri.strip())
        .order_by(Document.created_at.desc())
        .limit(1)
    )
