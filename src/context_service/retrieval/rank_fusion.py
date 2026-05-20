from __future__ import annotations

from context_service.retrieval.types import RetrievedChunk

RRF_K = 60
MAX_ENTITY_BONUS = 0.25


def reciprocal_rank_fusion(rank: int, *, weight: float = 1.0) -> float:
    return weight / float(RRF_K + rank)


def bounded_entity_bonus(weight: float | None) -> float:
    if weight is None:
        return 0.0
    return min(MAX_ENTITY_BONUS, max(0.0, weight) * 0.1)


def sort_fused_results(results: list[RetrievedChunk]) -> list[RetrievedChunk]:
    return sorted(
        results,
        key=lambda item: (
            -(item.fusion_score or 0.0),
            item.vector_rank or 10**9,
            item.lexical_rank or 10**9,
            item.entity_rank or 10**9,
            item.chunk_index,
        ),
    )
