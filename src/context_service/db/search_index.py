from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from typing import TYPE_CHECKING
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from context_service.db.models import Chunk
from context_service.db.models import ChunkSearchIndex
from context_service.db.models import Document
from context_service.db.models import DocumentEntity
from context_service.db.models import Entity
from context_service.db.models import EntityAlias
from context_service.db.models import SourceFile
from context_service.pipeline.search_document import build_chunk_search_text

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass(frozen=True, slots=True)
class SearchIndexRebuildResult:
    requested_document_id: str | None
    documents_processed: int
    chunks_indexed: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def rebuild_chunk_search_index(
    session: Session,
    *,
    document_id: uuid.UUID | str | None = None,
) -> SearchIndexRebuildResult:
    filter_document_id = str(document_id) if document_id is not None else None
    rows = session.execute(_build_chunk_rows_statement(filter_document_id)).mappings().all()
    if not rows:
        return SearchIndexRebuildResult(
            requested_document_id=filter_document_id,
            documents_processed=0,
            chunks_indexed=0,
        )

    document_ids = sorted({str(row["document_id"]) for row in rows})
    entity_terms = _load_document_entity_terms(session, document_ids)

    for row in rows:
        document_terms = entity_terms.get(str(row["document_id"]), {"display_names": [], "aliases": []})
        search_text = build_chunk_search_text(
            row["content"],
            document_title=row["title"],
            source_display_name=row["display_name"],
            source_uri=row["source_uri"],
            entity_display_names=document_terms["display_names"],
            entity_aliases=document_terms["aliases"],
        )
        existing = session.get(ChunkSearchIndex, row["chunk_id"])
        if existing is None:
            session.add(
                ChunkSearchIndex(
                    chunk_id=row["chunk_id"],
                    document_id=row["document_id"],
                    search_text=search_text,
                )
            )
        else:
            existing.document_id = row["document_id"]
            existing.search_text = search_text

    return SearchIndexRebuildResult(
        requested_document_id=filter_document_id,
        documents_processed=len(document_ids),
        chunks_indexed=len(rows),
    )


def _build_chunk_rows_statement(document_id: str | None):
    statement = (
        select(
            Chunk.id.label("chunk_id"),
            Chunk.document_id.label("document_id"),
            Chunk.content,
            Document.title,
            SourceFile.display_name,
            SourceFile.source_uri,
        )
        .join(Document, Document.id == Chunk.document_id)
        .join(SourceFile, SourceFile.id == Document.source_file_id)
        .order_by(Document.created_at.asc(), Chunk.chunk_index.asc())
    )
    if document_id is not None:
        statement = statement.where(Chunk.document_id == uuid.UUID(document_id))
    return statement


def _load_document_entity_terms(session: Session, document_ids: list[str]) -> dict[str, dict[str, list[str]]]:
    if not document_ids:
        return {}

    rows = session.execute(
        select(
            DocumentEntity.document_id,
            Entity.display_name,
            EntityAlias.alias_text,
        )
        .join(Entity, Entity.id == DocumentEntity.entity_id)
        .outerjoin(EntityAlias, EntityAlias.entity_id == Entity.id)
        .where(DocumentEntity.document_id.in_([uuid.UUID(value) for value in document_ids]))
    ).mappings().all()

    terms: dict[str, dict[str, list[str]]] = {}
    for row in rows:
        key = str(row["document_id"])
        entry = terms.setdefault(key, {"display_names": [], "aliases": []})
        display_name = (row["display_name"] or "").strip()
        alias_text = (row["alias_text"] or "").strip()
        if display_name and display_name not in entry["display_names"]:
            entry["display_names"].append(display_name)
        if alias_text and alias_text not in entry["aliases"]:
            entry["aliases"].append(alias_text)
    return terms
