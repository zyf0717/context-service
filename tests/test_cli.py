from __future__ import annotations

import json
from pathlib import Path
import uuid

from typer.testing import CliRunner

from context_service.cli.main import app
from context_service.connectors.entity_manifest_processor import EntityManifestIngestionResult
from context_service.connectors.entity_manifest_generator import EntityManifestGenerationResult
from context_service.db.search_index import SearchIndexRebuildResult
from context_service.retrieval import DEFAULT_RETRIEVAL_QUERY
from context_service.retrieval import RetrievalMode
from context_service.retrieval.vector_search import RetrievedChunk


runner = CliRunner()


class _LoggerStub:
    def warning(self, *_args, **_kwargs) -> None:
        return None

    def info(self, *_args, **_kwargs) -> None:
        return None


def test_query_similar_command_uses_default_query(monkeypatch) -> None:
    calls: list[tuple[str, int, RetrievalMode, bool]] = []

    monkeypatch.setattr("context_service.cli.main.get_settings", lambda: object())
    monkeypatch.setattr("context_service.cli.main.configure_logging", lambda *_: None)
    monkeypatch.setattr("context_service.cli.main.get_logger", lambda *_: _LoggerStub())
    monkeypatch.setattr("context_service.cli.main.verify_embedding_runtime", lambda *_: {"warnings": []})
    monkeypatch.setattr("context_service.cli.main.verify_database_runtime", lambda *_: None)

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr("context_service.cli.main.session_scope", lambda: _FakeSession())
    monkeypatch.setattr(
        "context_service.cli.main.retrieve_chunks",
        lambda _session, query, limit, mode, debug, settings: calls.append((query, limit, mode, debug))
        or [
            RetrievedChunk(
                chunk_id=str(uuid.uuid4()),
                chunk_index=0,
                content="Stable retrieval content.",
                content_hash="abc123",
                citation_label="sample.md#chunk-1",
                distance=0.123,
                document_id=str(uuid.uuid4()),
                embedding_model="hashing-v1",
                mime_type="text/markdown",
                source_file_id=str(uuid.uuid4()),
                source_uri="file:///tmp/sample.md",
                title="sample.md",
                retrieval_legs=["vector"],
                vector_rank=1,
            )
        ],
    )

    result = runner.invoke(app, ["query-similar"])

    assert result.exit_code == 0
    assert calls == [(DEFAULT_RETRIEVAL_QUERY, 10, RetrievalMode.HYBRID, False)]
    assert json.loads(result.stdout)[0]["citation_label"] == "sample.md#chunk-1"


def test_query_similar_command_allows_mode_and_debug_override(monkeypatch) -> None:
    calls: list[tuple[str, int, RetrievalMode, bool]] = []
    embedding_checks: list[object] = []

    monkeypatch.setattr("context_service.cli.main.get_settings", lambda: object())
    monkeypatch.setattr("context_service.cli.main.configure_logging", lambda *_: None)
    monkeypatch.setattr("context_service.cli.main.get_logger", lambda *_: _LoggerStub())
    monkeypatch.setattr(
        "context_service.cli.main.verify_embedding_runtime",
        lambda *_: embedding_checks.append(True) or {"warnings": []},
    )
    monkeypatch.setattr("context_service.cli.main.verify_database_runtime", lambda *_: None)

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr("context_service.cli.main.session_scope", lambda: _FakeSession())
    monkeypatch.setattr(
        "context_service.cli.main.retrieve_chunks",
        lambda _session, query, limit, mode, debug, settings: calls.append((query, limit, mode, debug)) or [],
    )

    result = runner.invoke(
        app,
        ["query-similar", "--query", "custom semantic query", "--limit", "3", "--mode", "hybrid", "--debug"],
    )

    assert result.exit_code == 0
    assert calls == [("custom semantic query", 3, RetrievalMode.HYBRID, True)]
    assert len(embedding_checks) == 1
    assert json.loads(result.stdout) == []


def test_generate_entity_manifest_command_outputs_json(monkeypatch, tmp_path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir()

    monkeypatch.setattr("context_service.cli.main.get_settings", lambda: object())
    monkeypatch.setattr("context_service.cli.main.configure_logging", lambda *_: None)
    monkeypatch.setattr("context_service.cli.main.get_logger", lambda *_: _LoggerStub())
    monkeypatch.setattr("context_service.cli.main.verify_embedding_runtime", lambda *_: {"warnings": []})
    monkeypatch.setattr("context_service.cli.main.verify_database_runtime", lambda *_: None)

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def commit(self) -> None:
            return None

    monkeypatch.setattr("context_service.cli.main.session_scope", lambda: _FakeSession())
    monkeypatch.setattr(
        "context_service.cli.main.generate_entity_manifest",
        lambda _session, path, *, settings=None: EntityManifestGenerationResult(
            input_path=str(path),
            resolved_input_path=str(path),
            manifest_path=str(Path(path) / "entity_manifest.yaml"),
            files_discovered=3,
            entity_count=3,
            document_link_count=3,
        ),
    )

    result = runner.invoke(app, ["generate-entity-manifest", str(source_dir)])

    assert result.exit_code == 0
    assert json.loads(result.stdout) == {
        "document_link_count": 3,
        "entity_count": 3,
        "files_discovered": 3,
        "input_path": str(source_dir),
        "manifest_path": str(source_dir / "entity_manifest.yaml"),
        "resolved_input_path": str(source_dir),
    }


def test_ingest_entity_manifest_command_outputs_json(monkeypatch, tmp_path) -> None:
    manifest_path = tmp_path / "entity-manifest.yaml"
    manifest_path.write_text("entities: []\n", encoding="utf-8")

    monkeypatch.setattr("context_service.cli.main.get_settings", lambda: object())
    monkeypatch.setattr("context_service.cli.main.configure_logging", lambda *_: None)
    monkeypatch.setattr("context_service.cli.main.get_logger", lambda *_: _LoggerStub())
    monkeypatch.setattr("context_service.cli.main.verify_database_runtime", lambda *_: None)

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def commit(self) -> None:
            return None

    monkeypatch.setattr("context_service.cli.main.session_scope", lambda: _FakeSession())
    monkeypatch.setattr(
        "context_service.cli.main.ingest_entity_manifest",
        lambda _session, path: EntityManifestIngestionResult(
            manifest_path=str(path),
            entity_count=2,
            alias_count=4,
            document_link_count=1,
        ),
    )

    result = runner.invoke(app, ["ingest-entity-manifest", str(manifest_path)])

    assert result.exit_code == 0
    assert json.loads(result.stdout) == {
        "alias_count": 4,
        "document_link_count": 1,
        "entity_count": 2,
        "manifest_path": str(manifest_path),
    }


def test_rebuild_search_index_command_outputs_json(monkeypatch) -> None:
    monkeypatch.setattr("context_service.cli.main.get_settings", lambda: object())
    monkeypatch.setattr("context_service.cli.main.configure_logging", lambda *_: None)
    monkeypatch.setattr("context_service.cli.main.verify_database_runtime", lambda *_: None)

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def commit(self) -> None:
            return None

    monkeypatch.setattr("context_service.cli.main.session_scope", lambda: _FakeSession())
    monkeypatch.setattr(
        "context_service.cli.main.rebuild_chunk_search_index",
        lambda _session, document_id=None: SearchIndexRebuildResult(
            requested_document_id=str(document_id) if document_id else None,
            documents_processed=1,
            chunks_indexed=3,
        ),
    )

    doc_id = uuid.uuid4()
    result = runner.invoke(app, ["rebuild-search-index", "--document-id", str(doc_id)])

    assert result.exit_code == 0
    assert json.loads(result.stdout) == {
        "chunks_indexed": 3,
        "documents_processed": 1,
        "requested_document_id": str(doc_id),
    }
