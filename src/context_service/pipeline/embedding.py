from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re

from context_service.pipeline.chunking import ChunkDraft

HASHING_EMBEDDING_DIMENSIONS = 256
# `hashing-v1` is intentionally a deterministic local/test baseline, not a production semantic model.
HASHING_EMBEDDING_MODEL = "hashing-v1"
HASHING_EMBEDDING_MODEL_LABEL = "deterministic-local-test-baseline"
BGE_SMALL_EN_V1_5_MODEL = "BAAI/bge-small-en-v1.5"
BGE_SMALL_EN_V1_5_DIMENSIONS = 384
BGE_SMALL_EN_V1_5_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_PERSISTED_EMBEDDING_DIMENSIONS = BGE_SMALL_EN_V1_5_DIMENSIONS

DEFAULT_EMBEDDING_DIMENSIONS = HASHING_EMBEDDING_DIMENSIONS
DEFAULT_EMBEDDING_MODEL = HASHING_EMBEDDING_MODEL
DEFAULT_EMBEDDING_MODEL_LABEL = HASHING_EMBEDDING_MODEL_LABEL
TOKEN_PATTERN = re.compile(r"\b[a-z0-9][a-z0-9_-]*\b")


@dataclass(frozen=True, slots=True)
class ChunkEmbeddingDraft:
    chunk_index: int
    citation_label: str
    embedding_model: str
    dimensions: int
    embedding_values: list[float]


@dataclass(frozen=True, slots=True)
class QueryEmbedding:
    embedding_model: str
    dimensions: int
    embedding_values: list[float]


def validate_runtime_embedding_configuration(
    *,
    embedding_backend: str,
    embedding_model_name: str,
    embedding_dimensions: int,
) -> None:
    if embedding_dimensions <= 0:
        raise ValueError("embedding_dimensions must be greater than zero.")

    if embedding_backend == "hashing":
        if embedding_model_name != HASHING_EMBEDDING_MODEL:
            raise ValueError(
                f"Embedding backend 'hashing' requires model '{HASHING_EMBEDDING_MODEL}', "
                f"got '{embedding_model_name}'."
            )
        return

    if embedding_backend in {"remote_http", "onnx", "sentence_transformer"}:
        if embedding_model_name != BGE_SMALL_EN_V1_5_MODEL:
            raise ValueError(
                f"Embedding backend '{embedding_backend}' currently supports only "
                f"'{BGE_SMALL_EN_V1_5_MODEL}', got '{embedding_model_name}'."
            )
        if embedding_dimensions != BGE_SMALL_EN_V1_5_DIMENSIONS:
            raise ValueError(
                f"Embedding backend '{embedding_backend}' currently requires "
                f"{BGE_SMALL_EN_V1_5_DIMENSIONS} dimensions, got {embedding_dimensions}."
            )
        return

    raise ValueError(f"Unsupported embedding backend: {embedding_backend!r}.")


def validate_persisted_embedding_configuration(
    *,
    embedding_backend: str,
    embedding_model_name: str,
    embedding_dimensions: int,
) -> None:
    validate_runtime_embedding_configuration(
        embedding_backend=embedding_backend,
        embedding_model_name=embedding_model_name,
        embedding_dimensions=embedding_dimensions,
    )
    if embedding_dimensions != DEFAULT_PERSISTED_EMBEDDING_DIMENSIONS:
        raise ValueError(
            "Persisted embeddings require "
            f"{DEFAULT_PERSISTED_EMBEDDING_DIMENSIONS} dimensions, got {embedding_dimensions}."
        )


def validate_chunk_embedding_drafts(
    chunk_embeddings: list[ChunkEmbeddingDraft],
    *,
    embedding_model: str,
    dimensions: int,
) -> None:
    for chunk_embedding in chunk_embeddings:
        if chunk_embedding.embedding_model != embedding_model:
            raise ValueError(
                "Generated chunk embedding model does not match active settings: "
                f"expected '{embedding_model}', got '{chunk_embedding.embedding_model}'."
            )
        if chunk_embedding.dimensions != dimensions:
            raise ValueError(
                "Generated chunk embedding dimensions do not match active settings: "
                f"expected {dimensions}, got {chunk_embedding.dimensions}."
            )
        if len(chunk_embedding.embedding_values) != dimensions:
            raise ValueError(
                "Generated chunk embedding vector length does not match active settings: "
                f"expected {dimensions}, got {len(chunk_embedding.embedding_values)}."
            )


def validate_query_embedding(
    query_embedding: QueryEmbedding,
    *,
    embedding_model: str,
    dimensions: int,
) -> None:
    if query_embedding.embedding_model != embedding_model:
        raise ValueError(
            "Generated query embedding model does not match active settings: "
            f"expected '{embedding_model}', got '{query_embedding.embedding_model}'."
        )
    if query_embedding.dimensions != dimensions:
        raise ValueError(
            "Generated query embedding dimensions do not match active settings: "
            f"expected {dimensions}, got {query_embedding.dimensions}."
        )
    if len(query_embedding.embedding_values) != dimensions:
        raise ValueError(
            "Generated query embedding vector length does not match active settings: "
            f"expected {dimensions}, got {len(query_embedding.embedding_values)}."
        )


def embed_chunk_drafts(
    chunk_drafts: list[ChunkDraft],
    *,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> list[ChunkEmbeddingDraft]:
    if dimensions <= 0:
        raise ValueError("dimensions must be greater than zero.")

    return [
        ChunkEmbeddingDraft(
            chunk_index=chunk_draft.chunk_index,
            citation_label=chunk_draft.citation_label,
            embedding_model=embedding_model,
            dimensions=dimensions,
            embedding_values=_embed_text(chunk_draft.content, dimensions),
        )
        for chunk_draft in chunk_drafts
    ]


def embed_query_text(
    query_text: str,
    *,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> QueryEmbedding:
    if dimensions <= 0:
        raise ValueError("dimensions must be greater than zero.")

    return QueryEmbedding(
        embedding_model=embedding_model,
        dimensions=dimensions,
        embedding_values=_embed_text(query_text, dimensions),
    )


def _embed_text(content: str, dimensions: int) -> list[float]:
    vector = [0.0] * dimensions
    tokens = TOKEN_PATTERN.findall(content.casefold())
    if not tokens:
        return vector

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], byteorder="big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        weight = 1.0 + (digest[5] / 255.0)
        vector[bucket] += sign * weight

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector

    return [value / norm for value in vector]
