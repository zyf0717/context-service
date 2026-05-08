from __future__ import annotations

import os
import sys
from types import ModuleType

import pytest

from context_service.config.settings import Settings
from context_service.pipeline import ChunkDraft
from context_service.pipeline.embedding import BGE_SMALL_EN_V1_5_DIMENSIONS
from context_service.pipeline.embedding import BGE_SMALL_EN_V1_5_MODEL
from context_service.pipeline.embedding import HASHING_EMBEDDING_MODEL
from context_service.pipeline.runtime_embedding import _configure_huggingface_download_behavior
from context_service.pipeline.runtime_embedding import _ensure_model_downloaded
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


def test_configure_huggingface_download_behavior_disables_xet(monkeypatch) -> None:
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    constants_module = ModuleType("huggingface_hub.constants")
    constants_module.HF_HUB_DISABLE_XET = False
    huggingface_hub_module = ModuleType("huggingface_hub")
    huggingface_hub_module.constants = constants_module
    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub_module)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", constants_module)

    _configure_huggingface_download_behavior()

    assert os.environ["HF_HUB_DISABLE_XET"] == "1"
    assert constants_module.HF_HUB_DISABLE_XET is True


def test_ensure_model_downloaded_avoids_deprecated_resume_download(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    class FakeHfHubHTTPError(Exception):
        pass

    def snapshot_download(*, repo_id: str, cache_dir: str | None, local_files_only: bool) -> str:
        calls.append(
            {
                "repo_id": repo_id,
                "cache_dir": cache_dir,
                "local_files_only": local_files_only,
            }
        )
        if local_files_only:
            raise FakeHfHubHTTPError("cache miss")
        return "/tmp/model"

    huggingface_hub_module = ModuleType("huggingface_hub")
    huggingface_hub_module.snapshot_download = snapshot_download
    utils_module = ModuleType("huggingface_hub.utils")
    utils_module.HfHubHTTPError = FakeHfHubHTTPError
    monkeypatch.setitem(sys.modules, "huggingface_hub", huggingface_hub_module)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils_module)

    _ensure_model_downloaded("BAAI/bge-small-en-v1.5", "tmp/models")

    assert calls == [
        {
            "repo_id": "BAAI/bge-small-en-v1.5",
            "cache_dir": "tmp/models",
            "local_files_only": True,
        },
        {
            "repo_id": "BAAI/bge-small-en-v1.5",
            "cache_dir": "tmp/models",
            "local_files_only": False,
        },
    ]


def test_embed_query_text_runtime_rejects_invalid_sentence_transformer_dimensions() -> None:
    with pytest.raises(ValueError, match="currently requires 384 dimensions"):
        embed_query_text_runtime(
            "stable hashing",
            settings=Settings(
                embedding_backend="sentence_transformer",
                embedding_dimensions=128,
                embedding_model_name=BGE_SMALL_EN_V1_5_MODEL,
                embedding_query_prefix="",
            ),
        )
