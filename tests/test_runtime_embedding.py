from __future__ import annotations

from context_service.config.settings import Settings
from context_service.pipeline import ChunkDraft
from context_service.pipeline.embedding import BGE_SMALL_EN_V1_5_DIMENSIONS
from context_service.pipeline.embedding import BGE_SMALL_EN_V1_5_MODEL
from context_service.pipeline.embedding import HASHING_EMBEDDING_MODEL
from context_service.pipeline.runtime_embedding import embed_chunk_drafts_runtime
from context_service.pipeline.runtime_embedding import embed_query_text_runtime
from tests.artifacts import write_json_artifact


def test_embed_chunk_drafts_runtime_uses_hashing_backend_settings() -> None:
    settings = Settings(
        embedding_backend="hashing",
        embedding_dimensions=384,
        embedding_model_name=HASHING_EMBEDDING_MODEL,
        embedding_query_prefix="",
    )
    chunk_drafts = [
        ChunkDraft(
            chunk_index=0,
            content="Stable retrieval systems need deterministic fallback embeddings.",
            char_start=0,
            char_end=62,
            citation_label="notes.md#chunk-1",
        )
    ]

    embeddings = embed_chunk_drafts_runtime(chunk_drafts, settings=settings)
    write_json_artifact(
        "runtime_embedding",
        "embed_chunk_drafts_runtime_uses_hashing_backend_settings",
        payload={"settings": settings, "embeddings": embeddings},
    )

    assert embeddings[0].embedding_model == HASHING_EMBEDDING_MODEL
    assert embeddings[0].dimensions == 384
    assert len(embeddings[0].embedding_values) == 384


def test_embed_query_text_runtime_uses_sentence_transformer_backend(monkeypatch) -> None:
    captured = {}

    class SentenceTransformerStub:
        def encode(self, texts, **kwargs):
            captured["texts"] = texts
            captured["kwargs"] = kwargs
            return [[0.25] * BGE_SMALL_EN_V1_5_DIMENSIONS]

    monkeypatch.setattr(
        "context_service.pipeline.runtime_embedding._get_sentence_transformer_model",
        lambda *_args: SentenceTransformerStub(),
    )
    settings = Settings(
        embedding_backend="sentence_transformer",
        embedding_dimensions=BGE_SMALL_EN_V1_5_DIMENSIONS,
        embedding_model_name=BGE_SMALL_EN_V1_5_MODEL,
        embedding_query_prefix="Represent this sentence for searching relevant passages: ",
    )

    embedding = embed_query_text_runtime("stable hashing", settings=settings)
    write_json_artifact(
        "runtime_embedding",
        "embed_query_text_runtime_uses_sentence_transformer_backend",
        payload={"settings": settings, "captured": captured, "embedding": embedding},
    )

    assert embedding.embedding_model == BGE_SMALL_EN_V1_5_MODEL
    assert embedding.dimensions == BGE_SMALL_EN_V1_5_DIMENSIONS
    assert captured["texts"] == ["Represent this sentence for searching relevant passages: stable hashing"]
    assert captured["kwargs"]["normalize_embeddings"] is True
