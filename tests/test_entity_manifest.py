from __future__ import annotations

from pathlib import Path

import pytest

from context_service.connectors.entity_manifest_processor import _normalized_alias_map
from context_service.connectors.entity_manifest_processor import load_entity_manifest
from context_service.connectors.entity_manifest_processor import validate_manifest_alias_collisions
from context_service.normalization import normalize_entity_key
from context_service.normalization import normalize_lookup_text
from context_service.schemas.entities import EntityManifest
from context_service.schemas.entities import EntityManifestDocumentLink
from context_service.schemas.entities import EntityManifestEntity


def test_load_entity_manifest_parses_entities_and_document_links(tmp_path: Path) -> None:
    manifest_path = tmp_path / "entity-manifest.yaml"
    manifest_path.write_text(
        """
entities:
  - key: Sample Project
    type: project
    display_name: Sample Project
    aliases:
      - SAMPLE_PROJECT
      - sample project

document_links:
  - source_uri: file:///tmp/sample.md
    entities:
      - key: Sample Project
        relation_type: primary
        weight: 1.0
""".strip()
        + "\n",
        encoding="utf-8",
    )

    manifest = load_entity_manifest(manifest_path)

    assert len(manifest.entities) == 1
    assert manifest.entities[0].display_name == "Sample Project"
    assert manifest.document_links[0].source_uri == "file:///tmp/sample.md"
    assert manifest.document_links[0].entities[0].relation_type == "primary"


def test_implicit_key_and_display_name_are_added_to_alias_map() -> None:
    entity = EntityManifestEntity(
        key="EXAMPLE_PROJECT_INTERNAL",
        type="project",
        display_name="EXAMPLE_PROJECT",
        aliases=["example project group", "EXAMPLE_PROJECT"],
    )

    alias_map = _normalized_alias_map(entity)

    assert alias_map == {
        "example project internal": "EXAMPLE_PROJECT_INTERNAL",
        "example project": "EXAMPLE_PROJECT",
        "example project group": "example project group",
    }


def test_validate_manifest_alias_collisions_rejects_cross_entity_collisions() -> None:
    manifest = EntityManifest(
        entities=[
            EntityManifestEntity(
                key="Entity One",
                type="project",
                display_name="Entity One",
                aliases=["ENTITY_ONE"],
            ),
            EntityManifestEntity(
                key="Entity Two",
                type="project",
                display_name="Entity Two",
                aliases=["entity one"],
            ),
        ],
        document_links=[],
    )

    with pytest.raises(ValueError, match="Alias collision"):
        validate_manifest_alias_collisions(manifest)


def test_validate_manifest_alias_collisions_considers_implicit_display_name_and_key() -> None:
    manifest = EntityManifest(
        entities=[
            EntityManifestEntity(
                key="example_project_internal",
                type="project",
                display_name="EXAMPLE_PROJECT",
                aliases=[],
            ),
            EntityManifestEntity(
                key="Entity Two",
                type="project",
                display_name="Entity Two",
                aliases=["example_project"],
            ),
        ],
        document_links=[],
    )

    with pytest.raises(ValueError, match="Alias collision"):
        validate_manifest_alias_collisions(manifest)


def test_normalization_keeps_similarly_named_entities_distinct() -> None:
    assert normalize_entity_key("Sample Project") == "sample_project"
    assert normalize_entity_key("Sample Project Other") == "sample_project_other"
    assert normalize_lookup_text("SAMPLE_PROJECT") == "sample project"
    assert normalize_lookup_text("sample-project-other") == "sample project other"
