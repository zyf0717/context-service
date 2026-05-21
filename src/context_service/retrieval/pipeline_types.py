from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

from context_service.retrieval.entity_resolver import ResolvedEntity
from context_service.retrieval.types import RetrievalMode
from context_service.retrieval.types import RetrievedChunk

if TYPE_CHECKING:
    from context_service.config.settings import Settings


@dataclass(frozen=True, slots=True)
class RetrievalRequestContext:
    normalized_query: str
    limit: int
    mode: RetrievalMode
    debug: bool
    settings: Settings | None = None


@dataclass(frozen=True, slots=True)
class QueryEntityResolution:
    resolved_entities: list[ResolvedEntity] = field(default_factory=list)
    priority_scope_entities: list[ResolvedEntity] = field(default_factory=list)
    scoped_document_ids: list[str] = field(default_factory=list)
    scope_applied: bool = False


@dataclass(frozen=True, slots=True)
class DocumentEntityContext:
    matched_document_entities: dict[str, list[str]] = field(default_factory=dict)
    document_entity_weights: dict[str, float] = field(default_factory=dict)
    scoped_document_ids: list[str] = field(default_factory=list)
    scope_applied: bool = False


@dataclass(frozen=True, slots=True)
class CandidateSet:
    vector_results: list[RetrievedChunk] = field(default_factory=list)
    lexical_results: list[RetrievedChunk] = field(default_factory=list)
    entity_results: list[RetrievedChunk] = field(default_factory=list)
    entity_weights: dict[str, float] = field(default_factory=dict)
    candidate_limit: int = 0


@dataclass(frozen=True, slots=True)
class FusedChunkResult:
    base: RetrievedChunk
    retrieval_legs: list[str]
    matched_entities: list[str]
    vector_rank: int | None = None
    lexical_rank: int | None = None
    entity_rank: int | None = None
    fusion_score: float | None = None
    debug: dict[str, Any] | None = None
