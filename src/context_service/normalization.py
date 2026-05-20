from __future__ import annotations

import re
import unicodedata

_NON_ALNUM_RE = re.compile(r"[^0-9a-z]+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_lookup_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip().lower()
    normalized = _NON_ALNUM_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized.strip()


def normalize_entity_key(value: str) -> str:
    normalized = normalize_lookup_text(value)
    if not normalized:
        raise ValueError("Entity key cannot be empty after normalization.")
    return normalized.replace(" ", "_")
