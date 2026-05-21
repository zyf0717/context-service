"""Source-specific ingestion adapters."""
from context_service.connectors.entity_manifest_processor import EntityManifestIngestionResult
from context_service.connectors.entity_manifest_processor import ingest_entity_manifest
from context_service.connectors.entity_manifest_processor import load_entity_manifest
from context_service.connectors.entity_manifest_generator import EntityManifestGenerationResult
from context_service.connectors.entity_manifest_generator import generate_entity_manifest
from context_service.connectors.local_files import LocalFileIngestionResult
from context_service.connectors.local_files import PreparedLocalDocument
from context_service.connectors.local_files import compute_content_hash
from context_service.connectors.local_files import collect_supported_local_files
from context_service.connectors.local_files import ingest_local_file
from context_service.connectors.local_files import ingest_local_path
from context_service.connectors.local_files import LocalPathIngestionResult
from context_service.connectors.local_files import normalize_document_content
from context_service.connectors.local_files import prepare_local_document

__all__ = [
    "EntityManifestGenerationResult",
    "EntityManifestIngestionResult",
    "LocalFileIngestionResult",
    "LocalPathIngestionResult",
    "collect_supported_local_files",
    "PreparedLocalDocument",
    "compute_content_hash",
    "generate_entity_manifest",
    "ingest_entity_manifest",
    "ingest_local_file",
    "ingest_local_path",
    "load_entity_manifest",
    "normalize_document_content",
    "prepare_local_document",
]
