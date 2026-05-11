from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from datetime import UTC
from datetime import datetime
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
import unicodedata
from urllib.parse import urljoin
from urllib.request import pathname2url
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from context_service.db.models import Chunk
from context_service.db.models import Document
from context_service.db.models import Embedding
from context_service.db.models import SourceFile
from context_service.logging import get_logger
from context_service.pipeline import ChunkDraft
from context_service.pipeline import ChunkEmbeddingDraft
from context_service.pipeline import chunk_document_content
from context_service.pipeline import embed_chunk_drafts
from context_service.pipeline import embed_chunk_drafts_runtime
from context_service.pipeline.embedding import validate_chunk_embedding_drafts
from context_service.pipeline.embedding import validate_persisted_embedding_configuration

if TYPE_CHECKING:
    from context_service.config.settings import Settings

SUPPORTED_TEXT_EXTENSIONS = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
}

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class PreparedLocalDocument:
    source_path: Path
    source_uri: str
    display_name: str
    mime_type: str
    normalized_content: str
    content_hash: str
    source_metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LocalFileIngestionResult:
    source_file_id: str
    document_id: str
    chunk_count: int
    embedding_count: int
    embedding_dimensions: int
    embedding_model: str | None
    source_created: bool
    document_created: bool
    source_uri: str
    content_hash: str
    mime_type: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LocalPathIngestionResult:
    input_path: str
    resolved_path: str
    files_discovered: int
    files_ingested: int
    results: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def collect_supported_local_files(path: str | Path) -> list[Path]:
    root_path = Path(path).expanduser().resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Local path does not exist: {root_path}")

    if root_path.is_file():
        return [root_path]
    if not root_path.is_dir():
        raise ValueError(f"Local path is neither a file nor a directory: {root_path}")

    supported_files = [
        candidate
        for candidate in root_path.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_TEXT_EXTENSIONS
    ]
    supported_files.sort(
        key=lambda candidate: (
            len(candidate.relative_to(root_path).parts),
            candidate.relative_to(root_path).as_posix(),
        )
    )
    return supported_files


def prepare_local_document(path: str | Path) -> PreparedLocalDocument:
    source_path = Path(path).expanduser().resolve()

    if not source_path.exists():
        raise FileNotFoundError(f"Local file does not exist: {source_path}")
    if not source_path.is_file():
        raise ValueError(f"Local path is not a file: {source_path}")

    extension = source_path.suffix.lower()
    mime_type = SUPPORTED_TEXT_EXTENSIONS.get(extension)
    if mime_type is None:
        raise ValueError(
            f"Unsupported file extension: {extension or '<none>'}. "
            "Only .txt, .md, and .markdown are supported."
        )

    raw_content = source_path.read_text(encoding="utf-8")
    normalized_content = normalize_document_content(raw_content)
    if not normalized_content.strip():
        raise ValueError(f"Local file is empty after normalization: {source_path}")

    stat_result = source_path.stat()
    source_metadata: dict[str, Any] = {
        "absolute_path": str(source_path),
        "extension": extension,
        "file_size_bytes": stat_result.st_size,
        "modified_at": datetime.fromtimestamp(stat_result.st_mtime, tz=UTC).isoformat(),
    }
    source_uri = urljoin("file:", pathname2url(str(source_path)))

    return PreparedLocalDocument(
        source_path=source_path,
        source_uri=source_uri,
        display_name=source_path.name,
        mime_type=mime_type,
        normalized_content=normalized_content,
        content_hash=compute_content_hash(normalized_content),
        source_metadata=source_metadata,
    )


def normalize_document_content(content: str) -> str:
    normalized = content.lstrip("\ufeff")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", normalized)


def compute_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def ingest_local_file(
    session: Session,
    path: str | Path,
    *,
    settings: Settings | None = None,
) -> LocalFileIngestionResult:
    prepared = prepare_local_document(path)
    return persist_prepared_document(session, prepared, settings=settings)


def ingest_local_path(
    session: Session,
    path: str | Path,
    *,
    settings: Settings | None = None,
) -> LocalPathIngestionResult:
    resolved_path = Path(path).expanduser().resolve()
    supported_files = collect_supported_local_files(resolved_path)
    if not supported_files:
        raise ValueError(f"Local directory does not contain supported files: {resolved_path}")

    results: list[dict[str, Any]] = []
    for local_file in supported_files:
        ingestion_result = ingest_local_file(session, local_file, settings=settings)
        results.append(
            {
                "file": local_file.name,
                "path": str(local_file),
                "result": ingestion_result.to_dict(),
            }
        )

    return LocalPathIngestionResult(
        input_path=str(path),
        resolved_path=str(resolved_path),
        files_discovered=len(supported_files),
        files_ingested=len(results),
        results=results,
    )


def persist_prepared_document(
    session: Session,
    prepared: PreparedLocalDocument,
    *,
    settings: Settings | None = None,
) -> LocalFileIngestionResult:
    chunking_kwargs: dict[str, Any] = {}
    if settings is not None and settings.chunking_backend == "llamaindex_sentence":
        chunking_kwargs = {
            "backend": settings.chunking_backend,
            "chunk_size_tokens": settings.chunk_size_tokens,
            "chunk_overlap_tokens": settings.chunk_overlap_tokens,
        }
    chunk_drafts = chunk_document_content(
        prepared.normalized_content,
        citation_prefix=prepared.display_name,
        **chunking_kwargs,
    )
    if settings is None:
        chunk_embeddings = embed_chunk_drafts(chunk_drafts)
    else:
        validate_persisted_embedding_configuration(
            embedding_backend=settings.embedding_backend,
            embedding_model_name=settings.embedding_model_name,
            embedding_dimensions=settings.embedding_dimensions,
        )
        chunk_embeddings = embed_chunk_drafts_runtime(chunk_drafts, settings=settings)
        validate_chunk_embedding_drafts(
            chunk_embeddings,
            embedding_model=settings.embedding_model_name,
            dimensions=settings.embedding_dimensions,
        )
    source_file = _get_source_file_by_uri(session, prepared.source_uri)
    source_created = False
    if source_file is None:
        source_file = SourceFile(
            source_type="local_file",
            source_uri=prepared.source_uri,
            display_name=prepared.display_name,
        )
        session.add(source_file)
        session.flush()
        if source_file.id is None:
            source_file.id = uuid.uuid4()
        source_created = True
    else:
        source_file.display_name = prepared.display_name
        source_file.updated_at = datetime.now(UTC)

    document = _get_document_by_hash(session, source_file.id, prepared.content_hash)
    document_created = False
    if document is None:
        document = Document(
            source_file_id=source_file.id,
            content_hash=prepared.content_hash,
            mime_type=prepared.mime_type,
            title=prepared.display_name,
            source_metadata=prepared.source_metadata,
            normalized_content=prepared.normalized_content,
        )
        session.add(document)
        session.flush()
        if document.id is None:
            document.id = uuid.uuid4()
        document_created = True
        _create_chunks_and_embeddings_for_document(
            session,
            document.id,
            chunk_drafts,
            chunk_embeddings,
        )

    logger.info(
        "Ingested local file",
        extra={
            "chunk_count": len(chunk_drafts),
            "embedding_count": len(chunk_embeddings),
            "source_uri": prepared.source_uri,
            "source_created": source_created,
            "document_created": document_created,
        },
    )
    return LocalFileIngestionResult(
        source_file_id=str(source_file.id),
        document_id=str(document.id),
        chunk_count=len(chunk_drafts),
        embedding_count=len(chunk_embeddings),
        embedding_dimensions=chunk_embeddings[0].dimensions if chunk_embeddings else 0,
        embedding_model=chunk_embeddings[0].embedding_model if chunk_embeddings else None,
        source_created=source_created,
        document_created=document_created,
        source_uri=prepared.source_uri,
        content_hash=prepared.content_hash,
        mime_type=prepared.mime_type,
    )


def _get_source_file_by_uri(session: Session, source_uri: str) -> SourceFile | None:
    return session.execute(
        select(SourceFile).where(SourceFile.source_uri == source_uri)
    ).scalar_one_or_none()


def _get_document_by_hash(
    session: Session,
    source_file_id: uuid.UUID,
    content_hash: str,
) -> Document | None:
    return session.execute(
        select(Document).where(
            Document.source_file_id == source_file_id,
            Document.content_hash == content_hash,
        )
    ).scalar_one_or_none()


def _create_chunks_and_embeddings_for_document(
    session: Session,
    document_id: uuid.UUID,
    chunk_drafts: list[ChunkDraft],
    chunk_embeddings: list[ChunkEmbeddingDraft],
) -> None:
    chunk_entities: list[Chunk] = []
    for chunk_draft in chunk_drafts:
        chunk_entity = Chunk(
            document_id=document_id,
            chunk_index=chunk_draft.chunk_index,
            content=chunk_draft.content,
            char_start=chunk_draft.char_start,
            char_end=chunk_draft.char_end,
            token_count=None,
            citation_label=chunk_draft.citation_label,
        )
        chunk_entities.append(chunk_entity)
        session.add(chunk_entity)

    if not chunk_entities:
        return

    session.flush()
    chunk_by_index = {chunk.chunk_index: chunk for chunk in chunk_entities}

    for chunk_embedding in chunk_embeddings:
        chunk_entity = chunk_by_index[chunk_embedding.chunk_index]
        session.add(
            Embedding(
                chunk_id=chunk_entity.id,
                embedding_model=chunk_embedding.embedding_model,
                dimensions=chunk_embedding.dimensions,
                embedding_values=chunk_embedding.embedding_values,
            )
        )

    if chunk_embeddings:
        session.flush()
