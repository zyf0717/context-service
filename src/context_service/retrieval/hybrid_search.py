from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from context_service.retrieval.entity_search import lookup_document_entity_matches
from context_service.retrieval.entity_search import retrieve_entity_linked_chunks
from context_service.retrieval.pipeline import fuse_candidate_results
from context_service.retrieval.pipeline import retrieve_chunks as run_retrieval_pipeline
from context_service.retrieval.pipeline import shape_results
from context_service.retrieval.types import RetrievalMode
from context_service.retrieval.types import RetrievedChunk

if TYPE_CHECKING:
    from context_service.config.settings import Settings


def retrieve_chunks(
    session: Session,
    query_text: str,
    *,
    limit: int = 5,
    mode: RetrievalMode = RetrievalMode.SEMANTIC,
    debug: bool = False,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    return run_retrieval_pipeline(
        session,
        query_text,
        limit=limit,
        mode=mode,
        debug=debug,
        settings=settings,
    )


def fuse_hybrid_results(
    *,
    vector_results: list[RetrievedChunk],
    lexical_results: list[RetrievedChunk],
    entity_results: list[RetrievedChunk],
    entity_weights: dict[str, float],
    matched_document_entities: dict[str, list[str]],
    debug: bool,
) -> list[RetrievedChunk]:
    return shape_results(
        fuse_candidate_results(
            vector_results=vector_results,
            lexical_results=lexical_results,
            entity_results=entity_results,
            entity_weights=entity_weights,
            matched_document_entities=matched_document_entities,
            debug=debug,
        )
    )


__all__ = [
    "fuse_hybrid_results",
    "lookup_document_entity_matches",
    "retrieve_chunks",
    "retrieve_entity_linked_chunks",
]
