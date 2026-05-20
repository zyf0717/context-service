from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from context_service.db.models import Chunk
from context_service.db.models import Document
from context_service.db.models import DocumentEntity
from context_service.db.models import Entity
from context_service.db.models import SourceFile
from context_service.retrieval.entity_resolver import ResolvedEntity
from context_service.retrieval.types import RetrievedChunk
from context_service.retrieval.types import map_row_to_retrieved_chunk


def lookup_document_entity_matches(
    session: Session,
    resolved_entities: list[ResolvedEntity],
) -> tuple[dict[str, list[str]], dict[str, float]]:
    if not resolved_entities:
        return {}, {}

    entity_rows = session.execute(
        select(
            DocumentEntity.document_id,
            DocumentEntity.weight,
            Entity.canonical_key,
        )
        .join(Entity, Entity.id == DocumentEntity.entity_id)
        .where(DocumentEntity.entity_id.in_([uuid.UUID(entity.entity_id) for entity in resolved_entities]))
    ).mappings().all()

    document_scores: dict[str, float] = {}
    document_entities: dict[str, list[str]] = {}
    for row in entity_rows:
        document_id = str(row["document_id"])
        document_scores[document_id] = max(float(row["weight"]), document_scores.get(document_id, 0.0))
        document_entities.setdefault(document_id, [])
        if row["canonical_key"] not in document_entities[document_id]:
            document_entities[document_id].append(row["canonical_key"])

    return {
        document_id: sorted(matched_entities)
        for document_id, matched_entities in document_entities.items()
    }, document_scores


def retrieve_entity_linked_chunks(
    session: Session,
    *,
    document_scores: dict[str, float],
    document_entities: dict[str, list[str]],
    limit: int,
) -> tuple[list[RetrievedChunk], dict[str, float]]:
    if not document_scores:
        return [], {}

    rows = session.execute(
        select(
            Chunk.id.label("chunk_id"),
            Chunk.chunk_index,
            Chunk.content,
            Chunk.citation_label,
            Document.id.label("document_id"),
            Document.content_hash,
            Document.mime_type,
            Document.title,
            SourceFile.id.label("source_file_id"),
            SourceFile.source_uri,
        )
        .join(Document, Document.id == Chunk.document_id)
        .join(SourceFile, SourceFile.id == Document.source_file_id)
        .where(Chunk.document_id.in_([uuid.UUID(value) for value in document_scores]))
        .order_by(Chunk.chunk_index.asc())
    ).mappings().all()

    ranked_rows = sorted(
        rows,
        key=lambda row: (-document_scores[str(row["document_id"])], row["chunk_index"]),
    )

    seen_documents: set[str] = set()
    results: list[RetrievedChunk] = []
    entity_weights: dict[str, float] = {}
    for row in ranked_rows:
        document_id = str(row["document_id"])
        if document_id in seen_documents:
            continue
        seen_documents.add(document_id)
        results.append(
            map_row_to_retrieved_chunk(
                row,
                retrieval_legs=["entity"],
                matched_entities=document_entities.get(document_id, []),
                entity_rank=len(results) + 1,
            )
        )
        entity_weights[str(row["chunk_id"])] = document_scores[document_id]
        if len(results) >= limit:
            break
    return results, entity_weights
