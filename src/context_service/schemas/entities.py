from __future__ import annotations

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field


class EntityManifestEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1)
    type: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    description: str | None = None
    aliases: list[str] = Field(default_factory=list)


class EntityManifestDocumentEntityLink(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1)
    relation_type: str = Field(default="primary", min_length=1)
    weight: float = Field(default=1.0, gt=0.0)


class EntityManifestDocumentLink(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_uri: str = Field(min_length=1)
    entities: list[EntityManifestDocumentEntityLink] = Field(default_factory=list)


class EntityManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entities: list[EntityManifestEntity] = Field(default_factory=list)
    document_links: list[EntityManifestDocumentLink] = Field(default_factory=list)
