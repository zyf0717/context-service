from fastapi import APIRouter

from context_service.config.settings import get_settings
from context_service.db import session_scope
from context_service.rag import build_rag_context_response
from context_service.rag import resolve_rag_context_filters
from context_service.rag.context_builder import prepare_rag_context_blocks
from context_service.retrieval import retrieve_chunks
from context_service.retrieval.entity_dictionary import build_entity_dictionary
from context_service.schemas.health import HealthResponse
from context_service.schemas.rag_context import RetrievalContextRequest
from context_service.schemas.rag_context import RetrievalContextResponse
from context_service.schemas.retrieval import RetrievalRequest
from context_service.schemas.retrieval import RetrievalResponse

router = APIRouter(tags=['system'])


@router.get('/health', response_model=HealthResponse)
def healthcheck() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status='ok',
        service=settings.service_name,
        environment=settings.environment,
    )


@router.post('/retrieve', response_model=RetrievalResponse, tags=['retrieval'])
def retrieve(request: RetrievalRequest) -> RetrievalResponse:
    settings = get_settings()
    with session_scope() as session:
        results = retrieve_chunks(
            session,
            request.query,
            limit=request.limit,
            mode=request.mode,
            debug=request.debug,
            settings=settings,
        )
        entity_dictionary = build_entity_dictionary(session, results)

    return RetrievalResponse(
        query=request.query,
        limit=request.limit,
        mode=request.mode,
        results=results,
        entity_dictionary=entity_dictionary,
    )


@router.post('/retrieve/context', response_model=RetrievalContextResponse, tags=['retrieval'])
def retrieve_context(request: RetrievalContextRequest) -> RetrievalContextResponse:
    settings = get_settings()
    effective_limit = request.limit or settings.rag_default_limit
    effective_mode = request.mode or settings.rag_default_mode
    effective_filters = resolve_rag_context_filters(request.filters, settings)

    with session_scope() as session:
        results = retrieve_chunks(
            session,
            request.query,
            limit=effective_limit,
            mode=effective_mode,
            debug=request.debug,
            settings=settings,
        )
        render_outcome = prepare_rag_context_blocks(results, filters=effective_filters)
        entity_dictionary = build_entity_dictionary(session, render_outcome.blocks)

    return build_rag_context_response(
        query=request.query,
        mode=effective_mode,
        retrieval_limit=effective_limit,
        results=results,
        filters=effective_filters,
        include_matched_entities=settings.rag_context_include_matched_entities,
        include_source_uri=settings.rag_context_include_source_uri,
        entity_dictionary=entity_dictionary,
        render_outcome=render_outcome,
    )
