from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from context_service.retrieval.entity_resolver import resolve_document_ids_for_entities
from context_service.retrieval.entity_resolver import resolve_query_entities
from context_service.retrieval.entity_search import lookup_document_entity_matches
from context_service.retrieval.entity_search import retrieve_entity_linked_chunks
from context_service.retrieval.lexical_search import retrieve_lexical_chunks
from context_service.retrieval.pipeline_types import CandidateSet
from context_service.retrieval.pipeline_types import DocumentEntityContext
from context_service.retrieval.pipeline_types import FusedChunkResult
from context_service.retrieval.pipeline_types import QueryEntityResolution
from context_service.retrieval.pipeline_types import RetrievalRequestContext
from context_service.retrieval.rank_fusion import bounded_entity_bonus
from context_service.retrieval.rank_fusion import reciprocal_rank_fusion
from context_service.retrieval.types import RetrievalMode
from context_service.retrieval.types import RetrievedChunk
from context_service.retrieval.vector_search import retrieve_similar_chunks

if TYPE_CHECKING:
    from context_service.config.settings import Settings

OVERSAMPLE_FACTOR = 3
VECTOR_WEIGHT = 1.0
LEXICAL_WEIGHT = 1.0
ENTITY_WEIGHT = 1.0
DEFAULT_PRIORITY_ENTITY_TYPES = ['project']
DEFAULT_PRIORITY_MATCH_MODE = 'phrase_boundary'



def retrieve_chunks(
    session: Session,
    query_text: str,
    *,
    limit: int = 5,
    mode: RetrievalMode = RetrievalMode.SEMANTIC,
    debug: bool = False,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    request = build_request_context(
        query_text,
        limit=limit,
        mode=mode,
        debug=debug,
        settings=settings,
    )
    entity_resolution = resolve_query_entities_for_request(session, request)
    document_entity_context = build_document_entity_context(session, request, entity_resolution)
    candidates = retrieve_candidate_sets(session, request, entity_resolution, document_entity_context)
    fused_results = assemble_ranked_results(request, candidates, document_entity_context)
    return shape_results(fused_results)[: request.limit]



def build_request_context(
    query_text: str,
    *,
    limit: int,
    mode: RetrievalMode,
    debug: bool,
    settings: Settings | None,
) -> RetrievalRequestContext:
    normalized_query = query_text.strip()
    if limit <= 0:
        raise ValueError('limit must be greater than zero.')
    if not normalized_query:
        raise ValueError('query_text cannot be empty.')
    return RetrievalRequestContext(
        normalized_query=normalized_query,
        limit=limit,
        mode=mode,
        debug=debug,
        settings=settings,
    )



def resolve_query_entities_for_request(
    session: Session,
    request: RetrievalRequestContext,
) -> QueryEntityResolution:
    priority_entity_types = (
        list(request.settings.retrieval_priority_entity_types)
        if request.settings is not None
        else list(DEFAULT_PRIORITY_ENTITY_TYPES)
    )
    priority_match_mode = (
        request.settings.retrieval_priority_match_mode
        if request.settings is not None
        else DEFAULT_PRIORITY_MATCH_MODE
    )
    resolved_entities, priority_scope_entities = resolve_query_entities(
        session,
        request.normalized_query,
        priority_entity_types=priority_entity_types,
        priority_match_mode=priority_match_mode,
    )

    scope_applied = bool(priority_scope_entities)
    scoped_document_ids: list[str] = []
    if scope_applied:
        scoped_document_ids = resolve_document_ids_for_entities(
            session,
            [entity.entity_id for entity in priority_scope_entities],
        )

    return QueryEntityResolution(
        resolved_entities=resolved_entities,
        priority_scope_entities=priority_scope_entities,
        scoped_document_ids=scoped_document_ids,
        scope_applied=scope_applied,
    )



def build_document_entity_context(
    session: Session,
    request: RetrievalRequestContext,
    entity_resolution: QueryEntityResolution,
) -> DocumentEntityContext:
    if entity_resolution.scope_applied and not entity_resolution.scoped_document_ids:
        return DocumentEntityContext(
            scoped_document_ids=[],
            scope_applied=True,
        )

    if request.mode == RetrievalMode.SEMANTIC:
        entities_for_context = entity_resolution.priority_scope_entities
    else:
        entities_for_context = entity_resolution.resolved_entities

    if not entities_for_context:
        return DocumentEntityContext(
            scoped_document_ids=list(entity_resolution.scoped_document_ids),
            scope_applied=entity_resolution.scope_applied,
        )

    matched_document_entities, document_entity_weights = lookup_document_entity_matches(
        session,
        entities_for_context,
    )
    if entity_resolution.scope_applied:
        scoped_ids = set(entity_resolution.scoped_document_ids)
        matched_document_entities = {
            document_id: entities
            for document_id, entities in matched_document_entities.items()
            if document_id in scoped_ids
        }
        document_entity_weights = {
            document_id: weight
            for document_id, weight in document_entity_weights.items()
            if document_id in scoped_ids
        }

    return DocumentEntityContext(
        matched_document_entities=matched_document_entities,
        document_entity_weights=document_entity_weights,
        scoped_document_ids=list(entity_resolution.scoped_document_ids),
        scope_applied=entity_resolution.scope_applied,
    )



def retrieve_candidate_sets(
    session: Session,
    request: RetrievalRequestContext,
    entity_resolution: QueryEntityResolution,
    document_entity_context: DocumentEntityContext,
) -> CandidateSet:
    candidate_limit = request.limit
    if request.mode == RetrievalMode.HYBRID:
        candidate_limit = max(request.limit * OVERSAMPLE_FACTOR, request.limit)

    if document_entity_context.scope_applied and not document_entity_context.scoped_document_ids:
        return CandidateSet(candidate_limit=candidate_limit)

    vector_results: list[RetrievedChunk] = []
    lexical_results: list[RetrievedChunk] = []
    entity_results: list[RetrievedChunk] = []
    entity_weights: dict[str, float] = {}

    vector_document_ids = (
        document_entity_context.scoped_document_ids
        if document_entity_context.scope_applied
        else None
    )
    lexical_document_ids = _resolve_lexical_document_scope(entity_resolution, document_entity_context)

    if request.mode in (RetrievalMode.SEMANTIC, RetrievalMode.HYBRID):
        vector_results = retrieve_similar_chunks(
            session,
            request.normalized_query,
            limit=candidate_limit,
            document_ids=vector_document_ids,
            settings=request.settings,
        )
    if request.mode in (RetrievalMode.LEXICAL, RetrievalMode.HYBRID):
        if lexical_document_ids is None or lexical_document_ids:
            lexical_results = retrieve_lexical_chunks(
                session,
                request.normalized_query,
                limit=candidate_limit,
                resolved_entities=entity_resolution.resolved_entities,
                document_ids=lexical_document_ids,
            )
    if request.mode == RetrievalMode.HYBRID:
        entity_results, entity_weights = retrieve_entity_linked_chunks(
            session,
            document_scores=document_entity_context.document_entity_weights,
            document_entities=document_entity_context.matched_document_entities,
            limit=candidate_limit,
        )

    return CandidateSet(
        vector_results=vector_results,
        lexical_results=lexical_results,
        entity_results=entity_results,
        entity_weights=entity_weights,
        candidate_limit=candidate_limit,
    )



def _resolve_lexical_document_scope(
    entity_resolution: QueryEntityResolution,
    document_entity_context: DocumentEntityContext,
) -> list[str] | None:
    if document_entity_context.scope_applied:
        return list(document_entity_context.scoped_document_ids)
    if entity_resolution.resolved_entities:
        return sorted(document_entity_context.matched_document_entities)
    return None



def assemble_ranked_results(
    request: RetrievalRequestContext,
    candidates: CandidateSet,
    document_entity_context: DocumentEntityContext,
) -> list[FusedChunkResult]:
    if request.mode == RetrievalMode.SEMANTIC:
        return [
            build_passthrough_result(result, document_entity_context)
            for result in candidates.vector_results
        ]
    if request.mode == RetrievalMode.LEXICAL:
        return [
            build_passthrough_result(result, document_entity_context)
            for result in candidates.lexical_results
        ]
    return fuse_candidate_results(
        vector_results=candidates.vector_results,
        lexical_results=candidates.lexical_results,
        entity_results=candidates.entity_results,
        entity_weights=candidates.entity_weights,
        matched_document_entities=document_entity_context.matched_document_entities,
        debug=request.debug,
    )



def build_passthrough_result(
    result: RetrievedChunk,
    document_entity_context: DocumentEntityContext,
) -> FusedChunkResult:
    matched_entities = set(result.matched_entities)
    matched_entities.update(document_entity_context.matched_document_entities.get(result.document_id, []))
    return FusedChunkResult(
        base=result,
        retrieval_legs=list(result.retrieval_legs),
        matched_entities=sorted(matched_entities),
        vector_rank=result.vector_rank,
        lexical_rank=result.lexical_rank,
        entity_rank=result.entity_rank,
        fusion_score=result.fusion_score,
        debug=result.debug,
    )



def fuse_candidate_results(
    *,
    vector_results: list[RetrievedChunk],
    lexical_results: list[RetrievedChunk],
    entity_results: list[RetrievedChunk],
    entity_weights: dict[str, float],
    matched_document_entities: dict[str, list[str]],
    debug: bool,
) -> list[FusedChunkResult]:
    by_chunk: dict[str, RetrievedChunk] = {}
    vector_map = {result.chunk_id: result for result in vector_results}
    lexical_map = {result.chunk_id: result for result in lexical_results}
    entity_map = {result.chunk_id: result for result in entity_results}

    for mapping in (entity_map, lexical_map, vector_map):
        for chunk_id, result in mapping.items():
            by_chunk.setdefault(chunk_id, result)

    fused_results: list[FusedChunkResult] = []
    for chunk_id, base in by_chunk.items():
        vector_result = vector_map.get(chunk_id)
        lexical_result = lexical_map.get(chunk_id)
        entity_result = entity_map.get(chunk_id)

        score = 0.0
        retrieval_legs: list[str] = []
        matched_entities = set(base.matched_entities)
        matched_entities.update(matched_document_entities.get(base.document_id, []))
        if vector_result is not None:
            score += reciprocal_rank_fusion(vector_result.vector_rank or 1, weight=VECTOR_WEIGHT)
            retrieval_legs.append('vector')
        if lexical_result is not None:
            score += reciprocal_rank_fusion(lexical_result.lexical_rank or 1, weight=LEXICAL_WEIGHT)
            retrieval_legs.append('lexical')
            matched_entities.update(lexical_result.matched_entities)
        if entity_result is not None:
            score += reciprocal_rank_fusion(entity_result.entity_rank or 1, weight=ENTITY_WEIGHT)
            score += bounded_entity_bonus(entity_weights.get(chunk_id))
            retrieval_legs.append('entity')
            matched_entities.update(entity_result.matched_entities)

        debug_payload = None
        if debug:
            debug_payload = {
                'vector_rank': vector_result.vector_rank if vector_result else None,
                'lexical_rank': lexical_result.lexical_rank if lexical_result else None,
                'entity_rank': entity_result.entity_rank if entity_result else None,
                'entity_weight': entity_weights.get(chunk_id),
                'retrieval_legs': retrieval_legs,
            }

        fused_results.append(
            FusedChunkResult(
                base=vector_result or lexical_result or entity_result or base,
                retrieval_legs=retrieval_legs,
                matched_entities=sorted(matched_entities),
                vector_rank=vector_result.vector_rank if vector_result else None,
                lexical_rank=lexical_result.lexical_rank if lexical_result else None,
                entity_rank=entity_result.entity_rank if entity_result else None,
                fusion_score=score,
                debug=debug_payload,
            )
        )

    return sort_fused_chunk_results(fused_results)



def shape_results(results: list[FusedChunkResult]) -> list[RetrievedChunk]:
    return [
        replace(
            result.base,
            retrieval_legs=result.retrieval_legs,
            matched_entities=result.matched_entities,
            vector_rank=result.vector_rank,
            lexical_rank=result.lexical_rank,
            entity_rank=result.entity_rank,
            fusion_score=result.fusion_score,
            debug=result.debug,
        )
        for result in results
    ]



def sort_fused_chunk_results(results: list[FusedChunkResult]) -> list[FusedChunkResult]:
    return sorted(
        results,
        key=lambda item: (
            -(item.fusion_score or 0.0),
            item.vector_rank or 10**9,
            item.lexical_rank or 10**9,
            item.entity_rank or 10**9,
            item.base.chunk_index,
        ),
    )
