from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from sqlalchemy.orm import Session

from context_service.connectors.entity_manifest_processor import (
    validate_manifest_alias_collisions,
)
from context_service.connectors.local_files import SUPPORTED_LOCAL_EXTENSIONS
from context_service.connectors.local_files import collect_supported_local_files
from context_service.connectors.local_files import ingest_local_file
from context_service.normalization import normalize_entity_key
from context_service.normalization import normalize_lookup_text
from context_service.schemas.entities import EntityManifest
from context_service.schemas.entities import EntityManifestDocumentEntityLink
from context_service.schemas.entities import EntityManifestDocumentLink
from context_service.schemas.entities import EntityManifestEntity

if TYPE_CHECKING:
    from context_service.config.settings import Settings

DEFAULT_MANIFEST_BASENAME = "entity_manifest"
DEFAULT_SINGLE_FILE_MANIFEST_SUFFIX = ".entity_manifest"
DEFAULT_PLACEHOLDER_ENTITY_TYPE = "unknown"
DEFAULT_DESCRIPTION_TEMPLATE = (
    "TODO: add description for {display_name}. Derived from {relative_path}."
)


@dataclass(frozen=True, slots=True)
class EntityManifestGenerationResult:
    input_path: str
    resolved_input_path: str
    manifest_path: str
    files_discovered: int
    entity_count: int
    document_link_count: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def generate_entity_manifest(
    session: Session,
    path: str | Path,
    *,
    settings: Settings | None = None,
) -> EntityManifestGenerationResult:
    input_path = Path(path).expanduser().resolve()
    source_files = _collect_manifest_source_files(input_path)

    for source_file in source_files:
        ingest_local_file(session, source_file, settings=settings)

    manifest = build_entity_manifest(input_path, source_files)
    validate_manifest_alias_collisions(manifest)

    manifest_path = _default_manifest_path(input_path)
    manifest_payload = manifest.model_dump(mode="python", exclude_none=True)
    manifest_text = (
        "# Generated manifest stub. Review placeholder fields before ingestion.\n\n"
        + yaml.safe_dump(manifest_payload, sort_keys=False, allow_unicode=True)
    )
    manifest_path.write_text(manifest_text, encoding="utf-8")

    return EntityManifestGenerationResult(
        input_path=str(path),
        resolved_input_path=str(input_path),
        manifest_path=str(manifest_path),
        files_discovered=len(source_files),
        entity_count=len(manifest.entities),
        document_link_count=len(manifest.document_links),
    )


def build_entity_manifest(
    input_path: str | Path, source_files: list[Path]
) -> EntityManifest:
    resolved_input_path = Path(input_path).expanduser().resolve()
    if not source_files:
        raise ValueError(
            f"Local path does not contain supported files: {resolved_input_path}"
        )

    entities: list[EntityManifestEntity] = []
    document_links: list[EntityManifestDocumentLink] = []
    seen_labels: set[str] = set()

    for source_file in source_files:
        label = _dedupe_label(
            _display_label_for_source(source_file, resolved_input_path), seen_labels
        )
        relative_path = _relative_path_for_source(source_file, resolved_input_path)
        entity = EntityManifestEntity(
            key=normalize_entity_key(label),
            type=DEFAULT_PLACEHOLDER_ENTITY_TYPE,
            display_name=label,
            description=DEFAULT_DESCRIPTION_TEMPLATE.format(
                display_name=label, relative_path=relative_path
            ),
            aliases=[label],
        )
        entities.append(entity)
        document_links.append(
            EntityManifestDocumentLink(
                source_uri=source_file.as_uri(),
                entities=[
                    EntityManifestDocumentEntityLink(
                        key=entity.key,
                        relation_type="primary",
                        weight=1.0,
                    )
                ],
            )
        )

    return EntityManifest(entities=entities, document_links=document_links)


def _collect_manifest_source_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        extension = input_path.suffix.lower()
        if extension not in SUPPORTED_LOCAL_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension: {extension or '<none>'}. "
                "Supported extensions are .txt, .md, .markdown, .pdf, .pptx, and .docx."
            )
    return collect_supported_local_files(input_path)


def _default_manifest_path(input_path: Path) -> Path:
    timestamp = _manifest_timestamp()
    if input_path.is_dir():
        candidate = input_path / f"{DEFAULT_MANIFEST_BASENAME}_{timestamp}.yaml"
    else:
        candidate = input_path.with_name(
            f"{input_path.stem}{DEFAULT_SINGLE_FILE_MANIFEST_SUFFIX}_{timestamp}.yaml"
        )
    return _allocate_unique_manifest_path(candidate)


def _allocate_unique_manifest_path(candidate: Path) -> Path:
    if not candidate.exists():
        return candidate

    suffix = 2
    while True:
        next_candidate = candidate.with_name(
            f"{candidate.stem}_{suffix}{candidate.suffix}"
        )
        if not next_candidate.exists():
            return next_candidate
        suffix += 1


def _manifest_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _display_label_for_source(source_file: Path, input_path: Path) -> str:
    if input_path.is_file():
        return source_file.stem

    relative_path = source_file.relative_to(input_path)
    label_path = relative_path.with_suffix("")
    return label_path.as_posix().replace("/", " / ")


def _relative_path_for_source(source_file: Path, input_path: Path) -> str:
    if input_path.is_file():
        return source_file.name
    return source_file.relative_to(input_path).as_posix()


def _dedupe_label(base_label: str, seen_labels: set[str]) -> str:
    candidate = base_label.strip()
    if not candidate:
        raise ValueError("Entity label cannot be empty.")

    suffix = 2
    while True:
        normalized = normalize_lookup_text(candidate)
        if normalized and normalized not in seen_labels:
            seen_labels.add(normalized)
            return candidate
        candidate = f"{base_label} ({suffix})"
        suffix += 1
