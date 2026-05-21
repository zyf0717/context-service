from __future__ import annotations

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

from context_service.retrieval.types import RetrievalMode
from context_service.schemas.entity_dictionary import EntityDictionaryEntry


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=10, ge=1, le=50)
    mode: RetrievalMode = RetrievalMode.HYBRID
    debug: bool = False


class RetrievalResult(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_id: str
    chunk_index: int
    content: str
    content_hash: str
    citation_label: str | None
    distance: float | None
    document_id: str
    embedding_model: str | None
    mime_type: str
    source_file_id: str
    source_uri: str
    title: str | None
    retrieval_legs: list[str] = Field(default_factory=list)
    matched_entities: list[str] = Field(default_factory=list)
    vector_rank: int | None = None
    lexical_rank: int | None = None
    entity_rank: int | None = None
    fusion_score: float | None = None
    debug: dict[str, object] | None = None


class RetrievalResponse(BaseModel):
    query: str
    limit: int
    mode: RetrievalMode
    results: list[RetrievalResult]
    entity_dictionary: dict[str, EntityDictionaryEntry] = Field(default_factory=dict)
