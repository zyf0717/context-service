from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
import uuid

from sqlalchemy import Select
from sqlalchemy import func
from sqlalchemy import select
from sqlalchemy.orm import Session

from context_service.db.models import Chunk
from context_service.db.models import ChunkSearchIndex
from context_service.db.models import Document
from context_service.db.models import SourceFile
from context_service.retrieval.entity_resolver import ResolvedEntity
from context_service.retrieval.entity_resolver import resolve_document_ids_for_entities
from context_service.retrieval.types import RetrievedChunk
from context_service.retrieval.types import map_row_to_retrieved_chunk


def retrieve_lexical_chunks(
    session: Session,
    query_text: str,
    *,
    limit: int = 5,
    resolved_entities: list[ResolvedEntity] | None = None,
) -> list[RetrievedChunk]:
    normalized_query = query_text.strip()
    if not normalized_query:
        raise ValueError("query_text cannot be empty.")
    if limit <= 0:
        raise ValueError("limit must be greater than zero.")

    document_ids: list[str] | None = None
    matched_entities = sorted({entity.canonical_key for entity in resolved_entities or []})
    if resolved_entities:
        document_ids = resolve_document_ids_for_entities(session, [entity.entity_id for entity in resolved_entities])
        if not document_ids:
            return []

    rows = session.execute(_build_lexical_statement(normalized_query, limit=limit, document_ids=document_ids)).mappings().all()
    return [
        map_row_to_retrieved_chunk(
            row,
            retrieval_legs=["lexical"],
            matched_entities=matched_entities,
            lexical_rank=index,
        )
        for index, row in enumerate(rows, start=1)
    ]


def _build_lexical_statement(
    query_text: str,
    *,
    limit: int,
    document_ids: list[str] | None,
) -> Select[tuple[Any, ...]]:
    ts_query = func.plainto_tsquery("simple", query_text)
    lexical_score = func.ts_rank_cd(ChunkSearchIndex.search_vector, ts_query).label("lexical_score")

    statement = (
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
            lexical_score,
        )
        .join(ChunkSearchIndex, ChunkSearchIndex.chunk_id == Chunk.id)
        .join(Document, Document.id == Chunk.document_id)
        .join(SourceFile, SourceFile.id == Document.source_file_id)
        .where(ChunkSearchIndex.search_vector.op("@@")(ts_query))
        .order_by(lexical_score.desc(), Chunk.chunk_index.asc())
        .limit(limit)
    )
    if document_ids is not None:
        statement = statement.where(Chunk.document_id.in_([uuid.UUID(value) for value in document_ids]))
    return statement
