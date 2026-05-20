from __future__ import annotations

from typing import Literal

from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator

from context_service.retrieval.types import RetrievalMode

RetrievalLeg = Literal["vector", "lexical", "entity"]


def _normalize_optional_string_list(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = value.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return normalized


class RagContextFilters(BaseModel):
    max_chunks: int | None = Field(default=None, ge=1)
    max_chunks_per_document: int | None = Field(default=None, ge=1)
    max_chars_per_chunk: int | None = Field(default=None, ge=1)
    max_total_chars: int | None = Field(default=None, ge=1)
    dedupe_by_document: bool | None = None
    require_entity_match: bool | None = None
    required_retrieval_legs: list[RetrievalLeg] | None = None
    min_fusion_score: float | None = None
    max_distance: float | None = Field(default=None, ge=0.0)
    allowed_mime_types: list[str] | None = None
    excluded_source_uri_prefixes: list[str] | None = None

    @field_validator(
        'allowed_mime_types',
        'excluded_source_uri_prefixes',
        'required_retrieval_legs',
        mode='after',
    )
    @classmethod
    def _normalize_string_lists(cls, values: list[str] | None) -> list[str] | None:
        return _normalize_optional_string_list(values)


class RetrievalContextRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int | None = Field(default=None, ge=1, le=50)
    mode: RetrievalMode | None = None
    debug: bool = False
    filters: RagContextFilters | None = None


class ContextBlock(BaseModel):
    rank: int
    chunk_id: str
    document_id: str
    citation_label: str | None
    title: str | None
    source_uri: str
    mime_type: str
    retrieval_legs: list[str] = Field(default_factory=list)
    matched_entities: list[str] = Field(default_factory=list)
    distance: float | None = None
    fusion_score: float | None = None
    content: str


class RetrievalContextResponse(BaseModel):
    query: str
    mode: RetrievalMode
    retrieval_limit: int
    context_blocks: list[ContextBlock] = Field(default_factory=list)
    context_text: str
    grounded_user_message: str
    matched_entities: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    truncated: bool = False
    applied_filters: dict[str, object] = Field(default_factory=dict)
