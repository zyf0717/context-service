from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from enum import StrEnum
from typing import Any


class RetrievalMode(StrEnum):
    SEMANTIC = "semantic"
    LEXICAL = "lexical"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: str
    chunk_index: int
    content: str
    content_hash: str
    citation_label: str | None
    document_id: str
    mime_type: str
    source_file_id: str
    source_uri: str
    title: str | None
    distance: float | None = None
    embedding_model: str | None = None
    retrieval_legs: list[str] = field(default_factory=list)
    matched_entities: list[str] = field(default_factory=list)
    vector_rank: int | None = None
    lexical_rank: int | None = None
    entity_rank: int | None = None
    fusion_score: float | None = None
    debug: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def map_row_to_retrieved_chunk(row: Any, **overrides: Any) -> RetrievedChunk:
    payload: dict[str, Any] = {
        "chunk_id": str(row["chunk_id"]),
        "chunk_index": row["chunk_index"],
        "content": row["content"],
        "content_hash": row["content_hash"],
        "citation_label": row["citation_label"],
        "document_id": str(row["document_id"]),
        "mime_type": row["mime_type"],
        "source_file_id": str(row["source_file_id"]),
        "source_uri": row["source_uri"],
        "title": row["title"],
        "distance": float(row["distance"]) if row.get("distance") is not None else None,
        "embedding_model": row.get("embedding_model"),
    }
    payload.update(overrides)
    return RetrievedChunk(**payload)
