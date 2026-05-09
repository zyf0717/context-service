import math

import pytest

from context_service.pipeline import ChunkDraft
from context_service.pipeline import DEFAULT_EMBEDDING_MODEL_LABEL
from context_service.pipeline import embed_chunk_drafts
from context_service.pipeline import embed_query_text
from context_service.pipeline.embedding import validate_persisted_embedding_configuration
from context_service.pipeline.embedding import validate_runtime_embedding_configuration
from tests.artifacts import write_json_artifact


def test_embed_chunk_drafts_is_deterministic() -> None:
    chunk_drafts = [
        ChunkDraft(
            chunk_index=0,
            content="Context retrieval systems benefit from stable embeddings.",
            char_start=0,
            char_end=58,
            citation_label="notes.md#chunk-1",
        )
    ]

    first = embed_chunk_drafts(chunk_drafts, dimensions=16)
    second = embed_chunk_drafts(chunk_drafts, dimensions=16)
    write_json_artifact(
        "embedding",
        "embed_chunk_drafts_is_deterministic",
        payload={
            "input_chunks": chunk_drafts,
            "embedding_backend_label": DEFAULT_EMBEDDING_MODEL_LABEL,
            "first_output": first,
            "second_output": second,
        },
    )

    assert first == second
    assert first[0].embedding_model == "hashing-v1"
    assert len(first[0].embedding_values) == 16


def test_embed_chunk_drafts_returns_normalized_vectors() -> None:
    chunk_drafts = [
        ChunkDraft(
            chunk_index=0,
            content="alpha beta gamma alpha",
            char_start=0,
            char_end=22,
            citation_label="notes.txt#chunk-1",
        )
    ]

    embeddings = embed_chunk_drafts(chunk_drafts, dimensions=8)
    norm = math.sqrt(sum(value * value for value in embeddings[0].embedding_values))
    write_json_artifact(
        "embedding",
        "embed_chunk_drafts_returns_normalized_vectors",
        payload={
            "input_chunks": chunk_drafts,
            "embedding_backend_label": DEFAULT_EMBEDDING_MODEL_LABEL,
            "output": embeddings,
            "norm": norm,
        },
    )

    assert math.isclose(norm, 1.0, rel_tol=1e-6)


def test_embed_query_text_is_deterministic() -> None:
    first = embed_query_text("stable retrieval")
    second = embed_query_text("stable retrieval")
    write_json_artifact(
        "embedding",
        "embed_query_text_is_deterministic",
        payload={
            "embedding_backend_label": DEFAULT_EMBEDDING_MODEL_LABEL,
            "first_output": first,
            "second_output": second,
        },
    )

    assert first == second
    assert first.embedding_model == "hashing-v1"
    assert first.dimensions == 256


def test_validate_runtime_embedding_configuration_rejects_backend_model_mismatch() -> None:
    with pytest.raises(ValueError, match="requires model 'hashing-v1'"):
        validate_runtime_embedding_configuration(
            embedding_backend="hashing",
            embedding_model_name="BAAI/bge-small-en-v1.5",
            embedding_dimensions=384,
        )


def test_validate_persisted_embedding_configuration_requires_schema_dimensions() -> None:
    with pytest.raises(ValueError, match="Persisted embeddings require 384 dimensions"):
        validate_persisted_embedding_configuration(
            embedding_backend="hashing",
            embedding_model_name="hashing-v1",
            embedding_dimensions=256,
        )


def test_validate_runtime_embedding_configuration_accepts_remote_http_bge_baseline() -> None:
    validate_runtime_embedding_configuration(
        embedding_backend="remote_http",
        embedding_model_name="BAAI/bge-small-en-v1.5",
        embedding_dimensions=384,
    )


def test_validate_runtime_embedding_configuration_rejects_invalid_onnx_dimensions() -> None:
    with pytest.raises(ValueError, match="Embedding backend 'onnx' currently requires 384 dimensions"):
        validate_runtime_embedding_configuration(
            embedding_backend="onnx",
            embedding_model_name="BAAI/bge-small-en-v1.5",
            embedding_dimensions=256,
        )
