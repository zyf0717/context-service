from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from context_service.db.models import Chunk
from context_service.db.models import Document
from context_service.db.models import DocumentEntity
from context_service.db.models import Entity
from context_service.db.models import SourceFile
from context_service.retrieval.entity_resolver import ResolvedEntity
from context_service.retrieval.entity_resolver import resolve_query_entities
from context_service.retrieval.lexical_search import retrieve_lexical_chunks
from context_service.retrieval.rank_fusion import bounded_entity_bonus
from context_service.retrieval.rank_fusion import reciprocal_rank_fusion
from context_service.retrieval.rank_fusion import sort_fused_results
from context_service.retrieval.types import RetrievalMode
from context_service.retrieval.types import RetrievedChunk
from context_service.retrieval.types import map_row_to_retrieved_chunk
from context_service.retrieval.vector_search import retrieve_similar_chunks

if TYPE_CHECKING:
    from context_service.config.settings import Settings

OVERSAMPLE_FACTOR = 3
VECTOR_WEIGHT = 1.0
LEXICAL_WEIGHT = 1.0
ENTITY_WEIGHT = 1.0


def retrieve_chunks(
    session: Session,
    query_text: str,
    *,
    limit: int = 5,
    mode: RetrievalMode = RetrievalMode.SEMANTIC,
    debug: bool = False,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    if limit <= 0:
        raise ValueError("limit must be greater than zero.")
    if not query_text.strip():
        raise ValueError("query_text cannot be empty.")

    if mode == RetrievalMode.SEMANTIC:
        return retrieve_similar_chunks(session, query_text, limit=limit, settings=settings)

    resolved_entities = resolve_query_entities(session, query_text)
    if mode == RetrievalMode.LEXICAL:
        return retrieve_lexical_chunks(
            session,
            query_text,
            limit=limit,
            resolved_entities=resolved_entities,
        )

    candidate_limit = max(limit * OVERSAMPLE_FACTOR, limit)
    vector_results = retrieve_similar_chunks(session, query_text, limit=candidate_limit, settings=settings)
    lexical_results = retrieve_lexical_chunks(
        session,
        query_text,
        limit=candidate_limit,
        resolved_entities=resolved_entities,
    )
    entity_results, entity_weights = retrieve_entity_linked_chunks(
        session,
        resolved_entities,
        limit=candidate_limit,
    )
    fused = fuse_hybrid_results(
        vector_results=vector_results,
        lexical_results=lexical_results,
        entity_results=entity_results,
        entity_weights=entity_weights,
        debug=debug,
    )
    return fused[:limit]


def retrieve_entity_linked_chunks(
    session: Session,
    resolved_entities: list[ResolvedEntity],
    *,
    limit: int,
) -> tuple[list[RetrievedChunk], dict[str, float]]:
    if not resolved_entities:
        return [], {}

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
        matched_entities = sorted(document_entities.get(document_id, []))
        results.append(
            map_row_to_retrieved_chunk(
                row,
                retrieval_legs=["entity"],
                matched_entities=matched_entities,
                entity_rank=len(results) + 1,
            )
        )
        entity_weights[str(row["chunk_id"])] = document_scores[document_id]
        if len(results) >= limit:
            break
    return results, entity_weights


def fuse_hybrid_results(
    *,
    vector_results: list[RetrievedChunk],
    lexical_results: list[RetrievedChunk],
    entity_results: list[RetrievedChunk],
    entity_weights: dict[str, float],
    debug: bool,
) -> list[RetrievedChunk]:
    by_chunk: dict[str, RetrievedChunk] = {}
    vector_map = {result.chunk_id: result for result in vector_results}
    lexical_map = {result.chunk_id: result for result in lexical_results}
    entity_map = {result.chunk_id: result for result in entity_results}

    for mapping in (entity_map, lexical_map, vector_map):
        for chunk_id, result in mapping.items():
            by_chunk.setdefault(chunk_id, result)

    fused_results: list[RetrievedChunk] = []
    for chunk_id, base in by_chunk.items():
        vector_result = vector_map.get(chunk_id)
        lexical_result = lexical_map.get(chunk_id)
        entity_result = entity_map.get(chunk_id)

        score = 0.0
        retrieval_legs: list[str] = []
        matched_entities = set(base.matched_entities)
        if vector_result is not None:
            score += reciprocal_rank_fusion(vector_result.vector_rank or 1, weight=VECTOR_WEIGHT)
            retrieval_legs.append("vector")
        if lexical_result is not None:
            score += reciprocal_rank_fusion(lexical_result.lexical_rank or 1, weight=LEXICAL_WEIGHT)
            retrieval_legs.append("lexical")
            matched_entities.update(lexical_result.matched_entities)
        if entity_result is not None:
            score += reciprocal_rank_fusion(entity_result.entity_rank or 1, weight=ENTITY_WEIGHT)
            score += bounded_entity_bonus(entity_weights.get(chunk_id))
            retrieval_legs.append("entity")
            matched_entities.update(entity_result.matched_entities)

        debug_payload = None
        if debug:
            debug_payload = {
                "vector_rank": vector_result.vector_rank if vector_result else None,
                "lexical_rank": lexical_result.lexical_rank if lexical_result else None,
                "entity_rank": entity_result.entity_rank if entity_result else None,
                "entity_weight": entity_weights.get(chunk_id),
                "retrieval_legs": retrieval_legs,
            }

        fused_results.append(
            replace(
                vector_result or lexical_result or entity_result or base,
                retrieval_legs=retrieval_legs,
                matched_entities=sorted(matched_entities),
                vector_rank=vector_result.vector_rank if vector_result else None,
                lexical_rank=lexical_result.lexical_rank if lexical_result else None,
                entity_rank=entity_result.entity_rank if entity_result else None,
                fusion_score=score,
                debug=debug_payload,
            )
        )

    return sort_fused_results(fused_results)
