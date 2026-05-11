from __future__ import annotations

import json
import uuid

from typer.testing import CliRunner

from context_service.cli.main import app
from context_service.retrieval import DEFAULT_RETRIEVAL_QUERY
from context_service.retrieval.vector_search import RetrievedChunk


runner = CliRunner()


def test_query_similar_command_uses_default_query(monkeypatch) -> None:
    calls: list[tuple[str, int]] = []

    monkeypatch.setattr("context_service.cli.main.get_settings", lambda: object())
    monkeypatch.setattr("context_service.cli.main.configure_logging", lambda *_: None)
    monkeypatch.setattr("context_service.cli.main.get_logger", lambda *_: type("Logger", (), {"warning": lambda *_a, **_k: None})())
    monkeypatch.setattr("context_service.cli.main.verify_embedding_runtime", lambda *_: {"warnings": []})
    monkeypatch.setattr("context_service.cli.main.verify_database_runtime", lambda *_: None)

    class _FakeSession:
        def __enter__(self):
            return object()

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr("context_service.cli.main.session_scope", lambda: _FakeSession())
    monkeypatch.setattr(
        "context_service.cli.main.retrieve_similar_chunks",
        lambda _session, query, limit, settings: calls.append((query, limit))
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
            )
        ],
    )

    result = runner.invoke(app, ["query-similar"])

    assert result.exit_code == 0
    assert calls == [(DEFAULT_RETRIEVAL_QUERY, 5)]
    assert json.loads(result.stdout)[0]["citation_label"] == "sample.md#chunk-1"


def test_query_similar_command_allows_query_override(monkeypatch) -> None:
    calls: list[tuple[str, int]] = []

    monkeypatch.setattr("context_service.cli.main.get_settings", lambda: object())
    monkeypatch.setattr("context_service.cli.main.configure_logging", lambda *_: None)
    monkeypatch.setattr("context_service.cli.main.get_logger", lambda *_: type("Logger", (), {"warning": lambda *_a, **_k: None})())
    monkeypatch.setattr("context_service.cli.main.verify_embedding_runtime", lambda *_: {"warnings": []})
    monkeypatch.setattr("context_service.cli.main.verify_database_runtime", lambda *_: None)

    class _FakeSession:
        def __enter__(self):
            return object()

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr("context_service.cli.main.session_scope", lambda: _FakeSession())
    monkeypatch.setattr(
        "context_service.cli.main.retrieve_similar_chunks",
        lambda _session, query, limit, settings: calls.append((query, limit)) or [],
    )

    result = runner.invoke(app, ["query-similar", "--query", "custom semantic query", "--limit", "3"])

    assert result.exit_code == 0
    assert calls == [("custom semantic query", 3)]
    assert json.loads(result.stdout) == []
