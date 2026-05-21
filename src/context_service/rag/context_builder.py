from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any
from typing import Iterable

from context_service.retrieval.types import RetrievalMode
from context_service.retrieval.types import RetrievedChunk
from context_service.schemas.entity_dictionary import EntityDictionaryEntry
from context_service.schemas.rag_context import ContextBlock
from context_service.schemas.rag_context import RagContextFilters
from context_service.schemas.rag_context import RetrievalContextResponse

_INLINE_WHITESPACE_RE = re.compile(r"[^\S\r\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True, slots=True)
class _RenderOutcome:
    blocks: list[ContextBlock]
    truncated: bool


def resolve_rag_context_filters(
    request_filters: RagContextFilters | None,
    settings: Any,
) -> RagContextFilters:
    defaults = RagContextFilters(
        max_chunks=settings.rag_context_max_chunks,
        max_chunks_per_document=settings.rag_context_max_chunks_per_document,
        max_chars_per_chunk=settings.rag_context_max_chars_per_chunk,
        max_total_chars=settings.rag_context_max_total_chars,
        dedupe_by_document=settings.rag_context_dedupe_by_document,
        require_entity_match=settings.rag_context_require_entity_match,
        required_retrieval_legs=list(settings.rag_context_required_retrieval_legs),
        min_fusion_score=settings.rag_context_min_fusion_score,
        max_distance=settings.rag_context_max_distance,
        allowed_mime_types=list(settings.rag_context_allowed_mime_types),
        excluded_source_uri_prefixes=list(settings.rag_context_excluded_source_uri_prefixes),
    )
    if request_filters is None:
        return defaults
    merged = defaults.model_dump()
    for key, value in request_filters.model_dump(exclude_none=True).items():
        merged[key] = value
    return RagContextFilters(**merged)


def prepare_rag_context_blocks(
    results: list[RetrievedChunk],
    *,
    filters: RagContextFilters,
) -> _RenderOutcome:
    filtered_results = _apply_post_filters(results, filters)
    capped_results, capped_truncated = _apply_result_caps(filtered_results, filters)
    render_outcome = _render_context_blocks(capped_results, filters=filters)
    return _RenderOutcome(
        blocks=render_outcome.blocks,
        truncated=capped_truncated or render_outcome.truncated,
    )


def build_rag_context_response(
    *,
    query: str,
    mode: RetrievalMode,
    retrieval_limit: int,
    results: list[RetrievedChunk],
    filters: RagContextFilters,
    include_matched_entities: bool,
    include_source_uri: bool,
    entity_dictionary: dict[str, EntityDictionaryEntry] | None = None,
    render_outcome: _RenderOutcome | None = None,
) -> RetrievalContextResponse:
    render_outcome = render_outcome or prepare_rag_context_blocks(results, filters=filters)

    context_text = _build_context_text(
        render_outcome.blocks,
        include_matched_entities=include_matched_entities,
        include_source_uri=include_source_uri,
        entity_dictionary=entity_dictionary or {},
    )
    grounded_user_message = _build_grounded_user_message(query, context_text)
    citations = _ordered_unique(_context_label(block) for block in render_outcome.blocks)
    matched_entities = _ordered_unique(
        entity
        for block in render_outcome.blocks
        for entity in block.matched_entities
    )

    return RetrievalContextResponse(
        query=query,
        mode=mode,
        retrieval_limit=retrieval_limit,
        context_blocks=render_outcome.blocks,
        context_text=context_text,
        grounded_user_message=grounded_user_message,
        matched_entities=matched_entities,
        citations=citations,
        truncated=render_outcome.truncated,
        applied_filters=filters.model_dump(mode='python'),
    )


def _apply_post_filters(
    results: list[RetrievedChunk],
    filters: RagContextFilters,
) -> list[RetrievedChunk]:
    filtered = list(results)

    if filters.allowed_mime_types:
        allowed_mime_types = {value.lower() for value in filters.allowed_mime_types}
        filtered = [result for result in filtered if result.mime_type.lower() in allowed_mime_types]

    if filters.excluded_source_uri_prefixes:
        prefixes = tuple(filters.excluded_source_uri_prefixes)
        filtered = [result for result in filtered if not result.source_uri.startswith(prefixes)]

    if filters.required_retrieval_legs:
        required_legs = set(filters.required_retrieval_legs)
        filtered = [
            result
            for result in filtered
            if required_legs.issubset(set(result.retrieval_legs))
        ]

    if filters.require_entity_match:
        filtered = [result for result in filtered if result.matched_entities]

    if filters.min_fusion_score is not None:
        filtered = [
            result
            for result in filtered
            if result.fusion_score is not None and result.fusion_score >= filters.min_fusion_score
        ]

    if filters.max_distance is not None:
        filtered = [
            result
            for result in filtered
            if result.distance is not None and result.distance <= filters.max_distance
        ]

    return filtered


def _apply_result_caps(
    results: list[RetrievedChunk],
    filters: RagContextFilters,
) -> tuple[list[RetrievedChunk], bool]:
    capped: list[RetrievedChunk] = []
    kept_document_ids: set[str] = set()
    document_counts: dict[str, int] = {}
    truncated = False

    for result in results:
        document_count = document_counts.get(result.document_id, 0)
        if filters.dedupe_by_document and result.document_id in kept_document_ids:
            continue
        if (
            filters.max_chunks_per_document is not None
            and document_count >= filters.max_chunks_per_document
        ):
            truncated = True
            continue
        if filters.max_chunks is not None and len(capped) >= filters.max_chunks:
            truncated = True
            break

        capped.append(result)
        kept_document_ids.add(result.document_id)
        document_counts[result.document_id] = document_count + 1

    return capped, truncated


def _render_context_blocks(
    results: list[RetrievedChunk],
    *,
    filters: RagContextFilters,
) -> _RenderOutcome:
    blocks: list[ContextBlock] = []
    total_chars = 0
    truncated = False

    for result in results:
        content = _normalize_excerpt(result.content)
        content, chunk_truncated = _truncate_text(content, filters.max_chars_per_chunk)
        truncated = truncated or chunk_truncated

        if filters.max_total_chars is not None:
            remaining_chars = filters.max_total_chars - total_chars
            if remaining_chars <= 0:
                truncated = True
                break
            content, total_truncated = _truncate_text(content, remaining_chars)
            truncated = truncated or total_truncated

        if not content:
            continue

        blocks.append(
            ContextBlock(
                rank=len(blocks) + 1,
                chunk_id=result.chunk_id,
                document_id=result.document_id,
                citation_label=result.citation_label,
                title=result.title,
                source_uri=result.source_uri,
                mime_type=result.mime_type,
                retrieval_legs=list(result.retrieval_legs),
                matched_entities=list(result.matched_entities),
                distance=result.distance,
                fusion_score=result.fusion_score,
                content=content,
            )
        )
        total_chars += len(content)

    return _RenderOutcome(blocks=blocks, truncated=truncated)


def _normalize_excerpt(content: str) -> str:
    lines = []
    for line in content.strip().splitlines():
        normalized_line = _INLINE_WHITESPACE_RE.sub(' ', line).strip()
        lines.append(normalized_line)
    normalized = '\n'.join(lines)
    normalized = _MULTI_NEWLINE_RE.sub('\n\n', normalized)
    return normalized.strip()


def _truncate_text(content: str, max_chars: int | None) -> tuple[str, bool]:
    if max_chars is None or len(content) <= max_chars:
        return content, False
    if max_chars <= 3:
        return content[:max_chars], True
    return content[: max_chars - 3].rstrip() + '...', True


def _build_context_text(
    blocks: list[ContextBlock],
    *,
    include_matched_entities: bool,
    include_source_uri: bool,
    entity_dictionary: dict[str, EntityDictionaryEntry],
) -> str:
    rendered_sections: list[str] = []
    entity_dictionary_text = _build_entity_dictionary_text(entity_dictionary)
    if entity_dictionary_text:
        rendered_sections.append(entity_dictionary_text)

    if not blocks:
        return '\n\n'.join(rendered_sections)

    rendered_blocks: list[str] = []
    for block in blocks:
        lines = [f'Source: {_context_label(block)}']
        if include_source_uri:
            lines.append(f'URI: {block.source_uri}')
        if include_matched_entities and block.matched_entities:
            lines.append(f"Relevant to: {', '.join(block.matched_entities)}")
        lines.append('Excerpt:')
        lines.append(block.content)
        rendered_blocks.append('\n'.join(lines))

    rendered_sections.extend(rendered_blocks)
    return '\n\n'.join(rendered_sections)


def _build_entity_dictionary_text(entity_dictionary: dict[str, EntityDictionaryEntry]) -> str:
    if not entity_dictionary:
        return ''

    lines = ['Entity dictionary:']
    for entity_key, entry in entity_dictionary.items():
        parts = [
            f'type={entry.type}',
            f'display_name={entry.display_name}',
        ]
        if entry.description:
            parts.append(f'description={entry.description}')
        lines.append(f"{entity_key}: {'; '.join(parts)}")
    return '\n'.join(lines)


def _build_grounded_user_message(query: str, context_text: str) -> str:
    if not context_text:
        return query
    return (
        '[Retrieved reference excerpts]\n\n'
        f'{context_text}\n\n'
        '[Current user question]\n'
        f'{query}'
    )


def _context_label(block: ContextBlock) -> str:
    if block.citation_label:
        return block.citation_label.strip()
    if block.title:
        return block.title.strip()
    return block.chunk_id


def _ordered_unique(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        ordered.append(text)
    return ordered
