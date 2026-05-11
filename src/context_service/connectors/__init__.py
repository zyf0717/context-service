"""Source-specific ingestion adapters."""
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
    "LocalFileIngestionResult",
    "LocalPathIngestionResult",
    "collect_supported_local_files",
    "PreparedLocalDocument",
    "compute_content_hash",
    "ingest_local_file",
    "ingest_local_path",
    "normalize_document_content",
    "prepare_local_document",
]
