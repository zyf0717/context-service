from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import uuid

import pytest

from context_service.connectors.local_files import PreparedLocalDocument
from context_service.connectors.local_files import ingest_local_file
from context_service.connectors.local_files import normalize_document_content
from context_service.connectors.local_files import persist_prepared_document
from context_service.connectors.local_files import prepare_local_document
from context_service.config.settings import Settings
from context_service.pipeline import ChunkDraft
from context_service.pipeline import ChunkEmbeddingDraft
from context_service.db.models import Chunk
from context_service.db.models import Document
from context_service.db.models import Embedding
from context_service.db.models import SourceFile
from tests.artifacts import write_json_artifact


class FakeSession:
    def __init__(self) -> None:
        self.added: list[object] = []
        self.flush_calls = 0

    def add(self, entity: object) -> None:
        self.added.append(entity)

    def flush(self) -> None:
        self.flush_calls += 1
        for entity in self.added:
            if getattr(entity, "id", None) is None:
                entity.id = uuid.uuid4()


def test_prepare_local_document_normalizes_and_hashes_content(tmp_path: Path) -> None:
    file_path = tmp_path / "notes.md"
    file_path.write_text("\ufeff# Heading\r\nLine one.\r\nLine two.\r", encoding="utf-8")

    prepared = prepare_local_document(file_path)
    write_json_artifact(
        "local_file_ingestion",
        "prepare_local_document_normalizes_and_hashes_content",
        payload={
            "input_path": file_path,
            "prepared_document": prepared,
        },
    )

    assert prepared.display_name == "notes.md"
    assert prepared.mime_type == "text/markdown"
    assert prepared.normalized_content == "# Heading\nLine one.\nLine two.\n"
    assert prepared.content_hash
    assert prepared.source_metadata["extension"] == ".md"
    assert prepared.source_metadata["absolute_path"] == str(file_path.resolve())


def test_prepare_local_document_rejects_unsupported_extension(tmp_path: Path) -> None:
    file_path = tmp_path / "notes.csv"
    file_path.write_text("a,b,c", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file extension"):
        prepare_local_document(file_path)
    write_json_artifact(
        "local_file_ingestion",
        "prepare_local_document_rejects_unsupported_extension",
        payload={
            "input_path": file_path,
            "error": "Unsupported file extension",
        },
    )


def test_normalize_document_content_rewrites_newlines() -> None:
    output = normalize_document_content("a\r\nb\rc")
    write_json_artifact(
        "local_file_ingestion",
        "normalize_document_content_rewrites_newlines",
        payload={"input": "a\\r\\nb\\rc", "output": output},
    )
    assert output == "a\nb\nc"


def test_ingest_local_file_creates_source_and_document(monkeypatch: pytest.MonkeyPatch) -> None:
    prepared = PreparedLocalDocument(
        source_path=Path("/tmp/notes.md"),
        source_uri="file:///tmp/notes.md",
        display_name="notes.md",
        mime_type="text/markdown",
        normalized_content="# Notes\nBody\n",
        content_hash="abc123",
        source_metadata={"absolute_path": "/tmp/notes.md"},
    )
    session = FakeSession()

    monkeypatch.setattr(
        "context_service.connectors.local_files.prepare_local_document",
        lambda _: prepared,
    )
    monkeypatch.setattr(
        "context_service.connectors.local_files._get_source_file_by_uri",
        lambda *_: None,
    )
    monkeypatch.setattr(
        "context_service.connectors.local_files._get_document_by_hash",
        lambda *_: None,
    )
    monkeypatch.setattr(
        "context_service.connectors.local_files.chunk_document_content",
        lambda *_, **__: [
            ChunkDraft(
                chunk_index=0,
                content="# Notes",
                char_start=0,
                char_end=7,
                citation_label="notes.md#chunk-1",
            )
        ],
    )
    monkeypatch.setattr(
        "context_service.connectors.local_files.embed_chunk_drafts",
        lambda *_: [
            ChunkEmbeddingDraft(
                chunk_index=0,
                citation_label="notes.md#chunk-1",
                embedding_model="hashing-v1",
                dimensions=16,
                embedding_values=[0.5] * 16,
            )
        ],
    )

    result = ingest_local_file(session, prepared.source_path)
    write_json_artifact(
        "local_file_ingestion",
        "ingest_local_file_creates_source_and_document",
        payload={
            "prepared_document": prepared,
            "result": result,
            "flush_calls": session.flush_calls,
            "session_added_types": [type(entity).__name__ for entity in session.added],
        },
    )

    assert result.source_created is True
    assert result.document_created is True
    assert result.chunk_count == 1
    assert result.embedding_count == 1
    assert result.embedding_dimensions == 16
    assert result.embedding_model == "hashing-v1"
    assert session.flush_calls == 4
    assert any(isinstance(entity, SourceFile) for entity in session.added)
    assert any(isinstance(entity, Document) for entity in session.added)
    assert any(isinstance(entity, Chunk) for entity in session.added)
    assert any(isinstance(entity, Embedding) for entity in session.added)


def test_ingest_local_file_reuses_existing_document(monkeypatch: pytest.MonkeyPatch) -> None:
    source_id = uuid.uuid4()
    document_id = uuid.uuid4()
    prepared = PreparedLocalDocument(
        source_path=Path("/tmp/notes.txt"),
        source_uri="file:///tmp/notes.txt",
        display_name="notes.txt",
        mime_type="text/plain",
        normalized_content="body",
        content_hash="hash",
        source_metadata={"absolute_path": "/tmp/notes.txt"},
    )
    existing_source = SourceFile(
        id=source_id,
        source_type="local_file",
        source_uri=prepared.source_uri,
        display_name=prepared.display_name,
    )
    existing_document = Document(
        id=document_id,
        source_file_id=source_id,
        content_hash=prepared.content_hash,
        mime_type=prepared.mime_type,
        title=prepared.display_name,
        source_metadata=prepared.source_metadata,
        normalized_content=prepared.normalized_content,
    )
    session = FakeSession()

    monkeypatch.setattr(
        "context_service.connectors.local_files.prepare_local_document",
        lambda _: prepared,
    )
    monkeypatch.setattr(
        "context_service.connectors.local_files._get_source_file_by_uri",
        lambda *_: existing_source,
    )
    monkeypatch.setattr(
        "context_service.connectors.local_files._get_document_by_hash",
        lambda *_: existing_document,
    )
    monkeypatch.setattr(
        "context_service.connectors.local_files.chunk_document_content",
        lambda *_, **__: [
            ChunkDraft(
                chunk_index=0,
                content="body",
                char_start=0,
                char_end=4,
                citation_label="notes.txt#chunk-1",
            )
        ],
    )
    monkeypatch.setattr(
        "context_service.connectors.local_files.embed_chunk_drafts",
        lambda *_: [
            ChunkEmbeddingDraft(
                chunk_index=0,
                citation_label="notes.txt#chunk-1",
                embedding_model="hashing-v1",
                dimensions=16,
                embedding_values=[0.25] * 16,
            )
        ],
    )

    result = ingest_local_file(session, prepared.source_path)
    write_json_artifact(
        "local_file_ingestion",
        "ingest_local_file_reuses_existing_document",
        payload={
            "prepared_document": prepared,
            "existing_source": existing_source,
            "existing_document": existing_document,
            "result": result,
            "session_added_types": [type(entity).__name__ for entity in session.added],
        },
    )

    assert result.source_created is False
    assert result.document_created is False
    assert result.chunk_count == 1
    assert result.embedding_count == 1
    assert result.embedding_dimensions == 16
    assert result.embedding_model == "hashing-v1"
    assert session.added == []


def test_persist_prepared_document_rejects_incompatible_persisted_embedding_settings() -> None:
    prepared = PreparedLocalDocument(
        source_path=Path("/tmp/notes.md"),
        source_uri="file:///tmp/notes.md",
        display_name="notes.md",
        mime_type="text/markdown",
        normalized_content="# Notes\nBody\n",
        content_hash="abc123",
        source_metadata={"absolute_path": "/tmp/notes.md"},
    )

    with pytest.raises(ValueError, match="Persisted embeddings require 384 dimensions"):
        persist_prepared_document(
            FakeSession(),
            prepared,
            settings=Settings(
                embedding_backend="hashing",
                embedding_dimensions=256,
                embedding_model_name="hashing-v1",
                embedding_query_prefix="",
            ),
        )
