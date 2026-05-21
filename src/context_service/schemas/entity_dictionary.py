from __future__ import annotations

from pydantic import BaseModel


class EntityDictionaryEntry(BaseModel):
    type: str
    display_name: str
    description: str | None = None
