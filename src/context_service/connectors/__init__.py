"""Source-specific ingestion adapters."""
from context_service.connectors.local_files import LocalFileIngestionResult
from context_service.connectors.local_files import PreparedLocalDocument
from context_service.connectors.local_files import compute_content_hash
from context_service.connectors.local_files import ingest_local_file
from context_service.connectors.local_files import normalize_document_content
from context_service.connectors.local_files import prepare_local_document

__all__ = [
    "LocalFileIngestionResult",
    "PreparedLocalDocument",
    "compute_content_hash",
    "ingest_local_file",
    "normalize_document_content",
    "prepare_local_document",
]
