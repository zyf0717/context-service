from __future__ import annotations

from collections.abc import Iterable


def build_chunk_search_text(
    chunk_content: str,
    *,
    document_title: str | None,
    source_display_name: str | None,
    source_uri: str,
    entity_display_names: Iterable[str],
    entity_aliases: Iterable[str],
) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for value in [
        chunk_content,
        document_title,
        source_display_name,
        source_uri,
        *entity_display_names,
        *entity_aliases,
    ]:
        text = (value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        parts.append(text)
    return "\n".join(parts)
