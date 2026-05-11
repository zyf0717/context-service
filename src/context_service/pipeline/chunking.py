from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DEFAULT_CHUNK_OVERLAP_CHARS = 200
DEFAULT_CHUNK_SIZE_CHARS = 1000
DEFAULT_CHUNK_OVERLAP_TOKENS = 50
DEFAULT_CHUNK_SIZE_TOKENS = 256
ChunkingBackend = Literal["native", "llamaindex_sentence"]


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    chunk_index: int
    content: str
    char_start: int
    char_end: int
    citation_label: str


def chunk_document_content(
    content: str,
    *,
    citation_prefix: str,
    chunk_size_chars: int = DEFAULT_CHUNK_SIZE_CHARS,
    chunk_overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
    backend: ChunkingBackend = "native",
    chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS,
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> list[ChunkDraft]:
    if backend == "native":
        _validate_native_chunking(
            chunk_size_chars=chunk_size_chars,
            chunk_overlap_chars=chunk_overlap_chars,
        )
    elif backend == "llamaindex_sentence":
        _validate_token_chunking(
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
        )
    else:
        raise ValueError(f"Unsupported chunking backend: {backend}")

    stripped_content = content.strip()
    if not stripped_content:
        return []

    if backend == "llamaindex_sentence":
        return _chunk_document_content_llamaindex(
            content,
            citation_prefix=citation_prefix,
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
        )
    return _chunk_document_content_native(
        content,
        citation_prefix=citation_prefix,
        chunk_size_chars=chunk_size_chars,
        chunk_overlap_chars=chunk_overlap_chars,
    )


def _validate_native_chunking(
    *,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
) -> None:
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be greater than zero.")
    if chunk_overlap_chars < 0:
        raise ValueError("chunk_overlap_chars cannot be negative.")
    if chunk_overlap_chars >= chunk_size_chars:
        raise ValueError("chunk_overlap_chars must be smaller than chunk_size_chars.")


def _validate_token_chunking(
    *,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
) -> None:
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be greater than zero.")
    if chunk_overlap_tokens < 0:
        raise ValueError("chunk_overlap_tokens cannot be negative.")
    if chunk_overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens.")


def _chunk_document_content_native(
    content: str,
    *,
    citation_prefix: str,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
) -> list[ChunkDraft]:
    chunks: list[ChunkDraft] = []
    start = 0
    content_length = len(content)

    while start < content_length:
        target_end = min(content_length, start + chunk_size_chars)
        end = _choose_chunk_end(content, start, target_end)
        adjusted_start, adjusted_end, chunk_text = _trim_chunk_window(content, start, end)

        if chunk_text:
            chunk_index = len(chunks)
            chunks.append(
                ChunkDraft(
                    chunk_index=chunk_index,
                    content=chunk_text,
                    char_start=adjusted_start,
                    char_end=adjusted_end,
                    citation_label=f"{citation_prefix}#chunk-{chunk_index + 1}",
                )
            )

        if end >= content_length:
            break
        next_start = max(0, end - chunk_overlap_chars)
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def _chunk_document_content_llamaindex(
    content: str,
    *,
    citation_prefix: str,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
) -> list[ChunkDraft]:
    try:
        from llama_index.core import Document as LlamaDocument
        from llama_index.core.node_parser import SentenceSplitter
    except ImportError as exc:
        raise RuntimeError(
            "llama-index-core is required for the llamaindex_sentence chunking backend."
        ) from exc

    splitter = SentenceSplitter(
        chunk_size=chunk_size_tokens,
        chunk_overlap=chunk_overlap_tokens,
        include_metadata=False,
    )
    nodes = splitter.get_nodes_from_documents(
        [LlamaDocument(text=content)],
        show_progress=False,
    )

    chunks: list[ChunkDraft] = []
    for node in nodes:
        if node.start_char_idx is None or node.end_char_idx is None:
            raise RuntimeError("LlamaIndex node parser did not return character offsets.")

        adjusted_start, adjusted_end, chunk_text = _trim_chunk_window(
            content,
            node.start_char_idx,
            node.end_char_idx,
        )
        if not chunk_text:
            continue

        chunk_index = len(chunks)
        chunks.append(
            ChunkDraft(
                chunk_index=chunk_index,
                content=chunk_text,
                char_start=adjusted_start,
                char_end=adjusted_end,
                citation_label=f"{citation_prefix}#chunk-{chunk_index + 1}",
            )
        )

    return chunks


def _choose_chunk_end(content: str, start: int, target_end: int) -> int:
    if target_end >= len(content):
        return len(content)

    search_start = min(len(content), start + max(1, (target_end - start) // 2))
    preferred_breaks = ("\n\n", "\n", ". ", " ")

    for marker in preferred_breaks:
        marker_index = content.rfind(marker, search_start, target_end)
        if marker_index != -1:
            return marker_index + len(marker.rstrip())

    return target_end


def _trim_chunk_window(content: str, start: int, end: int) -> tuple[int, int, str]:
    while start < end and content[start].isspace():
        start += 1
    while end > start and content[end - 1].isspace():
        end -= 1
    return start, end, content[start:end]
