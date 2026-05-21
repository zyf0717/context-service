from __future__ import annotations

from pathlib import Path

import pytest

from context_service.connectors.entity_manifest_processor import load_entity_manifest
from context_service.connectors.entity_manifest_generator import (
    DEFAULT_PLACEHOLDER_ENTITY_TYPE,
)
from context_service.connectors.entity_manifest_generator import generate_entity_manifest


class _SettingsStub:
    chunking_backend = "hashing"


def test_generate_entity_manifest_ingests_files_before_writing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    example_project_dir = tmp_path / "EXAMPLE_PROJECT"
    example_project_dir.mkdir()
    overview = example_project_dir / "overview.pdf"
    overview.write_bytes(b"%PDF-1.4\n")
    slides = example_project_dir / "slides.pptx"
    slides.write_bytes(b"pptx")
    ignored = tmp_path / "notes.csv"
    ignored.write_text("skip", encoding="utf-8")

    calls: list[Path] = []

    def _fake_ingest_local_file(_session, path: str | Path, *, settings=None):
        assert settings is settings_stub
        calls.append(Path(path).resolve())
        return object()

    settings_stub = _SettingsStub()
    monkeypatch.setattr(
        "context_service.connectors.entity_manifest_generator.ingest_local_file",
        _fake_ingest_local_file,
    )
    monkeypatch.setattr(
        "context_service.connectors.entity_manifest_generator._manifest_timestamp",
        lambda: "20260521_123456",
    )

    result = generate_entity_manifest(object(), tmp_path, settings=settings_stub)

    manifest_path = tmp_path / "entity_manifest_20260521_123456.yaml"
    assert result.manifest_path == str(manifest_path)
    assert result.files_discovered == 2
    assert manifest_path.exists()
    assert calls == [overview.resolve(), slides.resolve()]

    manifest = load_entity_manifest(manifest_path)

    assert [entity.key for entity in manifest.entities] == ["example_project_overview", "example_project_slides"]
    assert [entity.display_name for entity in manifest.entities] == ["EXAMPLE_PROJECT / overview", "EXAMPLE_PROJECT / slides"]
    assert all(entity.type == DEFAULT_PLACEHOLDER_ENTITY_TYPE for entity in manifest.entities)
    assert manifest.entities[0].description == (
        "TODO: add description for EXAMPLE_PROJECT / overview. Derived from EXAMPLE_PROJECT/overview.pdf."
    )
    assert manifest.entities[0].aliases == ["EXAMPLE_PROJECT / overview"]
    assert manifest.document_links[0].source_uri == overview.resolve().as_uri()
    assert manifest.document_links[1].source_uri == slides.resolve().as_uri()
    assert manifest.document_links[0].entities[0].key == "example_project_overview"
    assert manifest.document_links[1].entities[0].relation_type == "primary"


def test_generate_entity_manifest_avoids_overwriting_existing_directory_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_file = tmp_path / "Project Brief.md"
    source_file.write_text("content", encoding="utf-8")
    existing_manifest = tmp_path / "entity_manifest_20260521_123456.yaml"
    existing_manifest.write_text("original\n", encoding="utf-8")

    monkeypatch.setattr(
        "context_service.connectors.entity_manifest_generator.ingest_local_file",
        lambda _session, path, *, settings=None: object(),
    )
    monkeypatch.setattr(
        "context_service.connectors.entity_manifest_generator._manifest_timestamp",
        lambda: "20260521_123456",
    )

    result = generate_entity_manifest(object(), tmp_path)

    manifest_path = tmp_path / "entity_manifest_20260521_123456_2.yaml"
    assert result.manifest_path == str(manifest_path)
    assert existing_manifest.read_text(encoding="utf-8") == "original\n"
    assert manifest_path.exists()


def test_generate_entity_manifest_for_single_file_writes_sibling_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_file = tmp_path / "Project Brief.md"
    source_file.write_text("content", encoding="utf-8")

    calls: list[Path] = []
    monkeypatch.setattr(
        "context_service.connectors.entity_manifest_generator.ingest_local_file",
        lambda _session, path, *, settings=None: calls.append(Path(path).resolve()) or object(),
    )
    monkeypatch.setattr(
        "context_service.connectors.entity_manifest_generator._manifest_timestamp",
        lambda: "20260521_123456",
    )

    result = generate_entity_manifest(object(), source_file)

    manifest_path = tmp_path / "Project Brief.entity_manifest_20260521_123456.yaml"
    manifest = load_entity_manifest(manifest_path)

    assert result.manifest_path == str(manifest_path)
    assert calls == [source_file.resolve()]
    assert [entity.key for entity in manifest.entities] == ["project_brief"]
    assert [entity.display_name for entity in manifest.entities] == ["Project Brief"]
    assert manifest.document_links[0].source_uri == source_file.resolve().as_uri()


def test_generate_entity_manifest_rejects_unsupported_single_file(tmp_path: Path) -> None:
    source_file = tmp_path / "notes.csv"
    source_file.write_text("a,b\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file extension"):
        generate_entity_manifest(object(), source_file)
