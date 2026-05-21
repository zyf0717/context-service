from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
import uuid

from sqlalchemy import Select
from sqlalchemy import select
from sqlalchemy.orm import Session

from context_service.db.models import Chunk
from context_service.db.models import Document
from context_service.db.models import Embedding
from context_service.db.models import SourceFile
from context_service.pipeline import embed_query_text
from context_service.pipeline import embed_query_text_runtime
from context_service.pipeline.embedding import validate_persisted_embedding_configuration
from context_service.pipeline.embedding import validate_query_embedding
from context_service.retrieval.types import RetrievedChunk
from context_service.retrieval.types import map_row_to_retrieved_chunk

if TYPE_CHECKING:
    from context_service.config.settings import Settings



def retrieve_similar_chunks(
    session: Session,
    query_text: str,
    *,
    limit: int = 5,
    document_ids: list[str] | None = None,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    normalized_query = query_text.strip()
    if not normalized_query:
        raise ValueError('query_text cannot be empty.')
    if limit <= 0:
        raise ValueError('limit must be greater than zero.')
    if document_ids is not None and not document_ids:
        return []

    if settings is None:
        query_embedding = embed_query_text(normalized_query)
    else:
        validate_persisted_embedding_configuration(
            embedding_backend=settings.embedding_backend,
            embedding_model_name=settings.embedding_model_name,
            embedding_dimensions=settings.embedding_dimensions,
        )
        query_embedding = embed_query_text_runtime(normalized_query, settings=settings)
        validate_query_embedding(
            query_embedding,
            embedding_model=settings.embedding_model_name,
            dimensions=settings.embedding_dimensions,
        )

    statement = _build_retrieval_statement(
        query_embedding.embedding_values,
        embedding_model=query_embedding.embedding_model,
        dimensions=query_embedding.dimensions,
        limit=limit,
        document_ids=document_ids,
    )
    rows = session.execute(statement).mappings().all()

    return [
        map_row_to_retrieved_chunk(
            row,
            retrieval_legs=['vector'],
            vector_rank=index,
        )
        for index, row in enumerate(rows, start=1)
    ]



def _build_retrieval_statement(
    query_vector: list[float],
    *,
    embedding_model: str,
    dimensions: int,
    limit: int,
    document_ids: list[str] | None,
) -> Select[tuple[Any, ...]]:
    distance = Embedding.embedding_values.cosine_distance(query_vector).label('distance')

    statement = (
        select(
            Chunk.id.label('chunk_id'),
            Chunk.chunk_index,
            Chunk.content,
            Chunk.citation_label,
            Document.id.label('document_id'),
            Document.content_hash,
            Document.mime_type,
            Document.title,
            SourceFile.id.label('source_file_id'),
            SourceFile.source_uri,
            Embedding.embedding_model,
            distance,
        )
        .join(Embedding, Embedding.chunk_id == Chunk.id)
        .join(Document, Document.id == Chunk.document_id)
        .join(SourceFile, SourceFile.id == Document.source_file_id)
        .where(Embedding.embedding_model == embedding_model, Embedding.dimensions == dimensions)
        .order_by(distance.asc(), Chunk.chunk_index.asc())
        .limit(limit)
    )
    if document_ids is not None:
        statement = statement.where(Chunk.document_id.in_([uuid.UUID(value) for value in document_ids]))
    return statement
