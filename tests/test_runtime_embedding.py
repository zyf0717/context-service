from __future__ import annotations

import os
import json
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
from context_service.pipeline.runtime_embedding import clear_runtime_embedding_caches
from context_service.pipeline.runtime_embedding import embed_chunk_drafts_runtime
from context_service.pipeline.runtime_embedding import embed_query_text_runtime
from context_service.pipeline.runtime_embedding import verify_embedding_runtime
from tests.artifacts import write_json_artifact


@pytest.fixture(autouse=True)
def clear_runtime_caches() -> None:
    clear_runtime_embedding_caches()
    yield
    clear_runtime_embedding_caches()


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
    monkeypatch.setattr("context_service.pipeline.runtime_embedding._import_torch", lambda: object())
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


def test_embed_query_text_runtime_uses_remote_http_backend(monkeypatch) -> None:
    captured = {}

    class RemoteResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self) -> bytes:
            return json.dumps({"embeddings": [[0.5] * BGE_SMALL_EN_V1_5_DIMENSIONS]}).encode("utf-8")

    def fake_urlopen(request, timeout: float):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return RemoteResponse()

    monkeypatch.setattr("context_service.pipeline.runtime_embedding.urlopen", fake_urlopen)
    settings = Settings(
        embedding_backend="remote_http",
        embedding_dimensions=BGE_SMALL_EN_V1_5_DIMENSIONS,
        embedding_model_name=BGE_SMALL_EN_V1_5_MODEL,
        embedding_query_prefix="Represent this sentence for searching relevant passages: ",
        embedding_remote_bearer_token="secret-token",
        embedding_remote_timeout_seconds=12.5,
        embedding_remote_url="https://embed.example.internal/v1/embeddings",
    )

    embedding = embed_query_text_runtime("stable hashing", settings=settings)

    assert embedding.embedding_model == BGE_SMALL_EN_V1_5_MODEL
    assert embedding.dimensions == BGE_SMALL_EN_V1_5_DIMENSIONS
    assert captured["url"] == "https://embed.example.internal/v1/embeddings"
    assert captured["timeout"] == 12.5
    assert captured["headers"]["Authorization"] == "Bearer secret-token"
    assert captured["body"] == {
        "texts": ["Represent this sentence for searching relevant passages: stable hashing"],
        "model_name": BGE_SMALL_EN_V1_5_MODEL,
        "dimensions": BGE_SMALL_EN_V1_5_DIMENSIONS,
        "input_type": "query",
        "normalize": True,
    }


def test_embed_chunk_drafts_runtime_uses_onnx_backend(monkeypatch) -> None:
    captured = {}

    class FastEmbedStub:
        def embed(self, texts):
            captured["texts"] = texts
            return [[0.125] * BGE_SMALL_EN_V1_5_DIMENSIONS]

    monkeypatch.setattr(
        "context_service.pipeline.runtime_embedding._get_fastembed_model",
        lambda *_args: FastEmbedStub(),
    )
    settings = Settings(
        embedding_backend="onnx",
        embedding_dimensions=BGE_SMALL_EN_V1_5_DIMENSIONS,
        embedding_model_name=BGE_SMALL_EN_V1_5_MODEL,
        embedding_query_prefix="Represent this sentence for searching relevant passages: ",
    )
    chunk_drafts = [
        ChunkDraft(
            chunk_index=0,
            content="Stable retrieval systems need lightweight semantic embeddings.",
            char_start=0,
            char_end=60,
            citation_label="notes.md#chunk-1",
        )
    ]

    embeddings = embed_chunk_drafts_runtime(chunk_drafts, settings=settings)

    assert embeddings[0].embedding_model == BGE_SMALL_EN_V1_5_MODEL
    assert embeddings[0].dimensions == BGE_SMALL_EN_V1_5_DIMENSIONS
    assert captured["texts"] == ["Stable retrieval systems need lightweight semantic embeddings."]


def test_verify_embedding_runtime_falls_back_to_onnx_cpu_when_sentence_transformer_cuda_fails(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "context_service.pipeline.runtime_embedding._preflight_sentence_transformer_runtime",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("PyTorch CUDA runtime is not available.")),
    )

    class FastEmbedStub:
        def embed(self, texts):
            return [[0.125] * BGE_SMALL_EN_V1_5_DIMENSIONS for _ in texts]

    monkeypatch.setattr(
        "context_service.pipeline.runtime_embedding._get_fastembed_model",
        lambda *_args: FastEmbedStub(),
    )

    settings = Settings(
        embedding_backend="sentence_transformer",
        embedding_model_name=BGE_SMALL_EN_V1_5_MODEL,
        embedding_dimensions=BGE_SMALL_EN_V1_5_DIMENSIONS,
        embedding_device="cuda",
        embedding_device_policy="require",
    )

    status = verify_embedding_runtime(settings)

    assert status["configured_backend"] == "sentence_transformer"
    assert status["effective_backend"] == "onnx"
    assert status["effective_device"] == "cpu"
    assert status["providers"] == ["CPUExecutionProvider"]
    assert status["warnings"]


def test_embed_query_text_runtime_uses_onnx_fallback_when_gpu_preflight_fails(monkeypatch) -> None:
    captured = {}

    monkeypatch.setattr(
        "context_service.pipeline.runtime_embedding._preflight_sentence_transformer_runtime",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("PyTorch CUDA runtime is not available.")),
    )

    class FastEmbedStub:
        def embed(self, texts):
            captured["texts"] = texts
            return [[0.125] * BGE_SMALL_EN_V1_5_DIMENSIONS]

    monkeypatch.setattr(
        "context_service.pipeline.runtime_embedding._get_fastembed_model",
        lambda *_args: FastEmbedStub(),
    )

    embedding = embed_query_text_runtime(
        "stable hashing",
        settings=Settings(
            embedding_backend="sentence_transformer",
            embedding_model_name=BGE_SMALL_EN_V1_5_MODEL,
            embedding_dimensions=BGE_SMALL_EN_V1_5_DIMENSIONS,
            embedding_query_prefix="Represent this sentence for searching relevant passages: ",
            embedding_device="cuda",
            embedding_device_policy="require",
        ),
    )

    assert embedding.embedding_model == BGE_SMALL_EN_V1_5_MODEL
    assert embedding.dimensions == BGE_SMALL_EN_V1_5_DIMENSIONS
    assert captured["texts"] == ["Represent this sentence for searching relevant passages: stable hashing"]


def test_verify_embedding_runtime_supports_metal_sentence_transformer(monkeypatch) -> None:
    captured = {}

    class MPSBackendStub:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def is_built() -> bool:
            return True

    class TorchStub:
        backends = type("Backends", (), {"mps": MPSBackendStub()})

        @staticmethod
        def zeros(*_args, device: str):
            captured["device"] = device
            return [0.0]

    class SentenceTransformerStub:
        def encode(self, *_args, **_kwargs):
            return [[0.25] * BGE_SMALL_EN_V1_5_DIMENSIONS]

    monkeypatch.setattr("context_service.pipeline.runtime_embedding._import_torch", lambda: TorchStub())
    monkeypatch.setattr(
        "context_service.pipeline.runtime_embedding._get_sentence_transformer_model",
        lambda *_args: SentenceTransformerStub(),
    )

    status = verify_embedding_runtime(
        Settings(
            embedding_backend="sentence_transformer",
            embedding_model_name=BGE_SMALL_EN_V1_5_MODEL,
            embedding_dimensions=BGE_SMALL_EN_V1_5_DIMENSIONS,
            embedding_device="metal",
            embedding_device_policy="auto",
        )
    )

    assert status["effective_backend"] == "sentence_transformer"
    assert status["effective_device"] == "mps"
    assert captured["device"] == "mps"


def test_verify_embedding_runtime_supports_rocm_sentence_transformer(monkeypatch) -> None:
    captured = {}

    class CudaStub:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 1

    class TorchStub:
        cuda = CudaStub()
        version = type("Version", (), {"cuda": None, "hip": "6.0"})

        @staticmethod
        def zeros(*_args, device: str):
            captured["device"] = device
            return [0.0]

    class SentenceTransformerStub:
        def encode(self, *_args, **_kwargs):
            return [[0.25] * BGE_SMALL_EN_V1_5_DIMENSIONS]

    monkeypatch.setattr("context_service.pipeline.runtime_embedding._import_torch", lambda: TorchStub())
    monkeypatch.setattr(
        "context_service.pipeline.runtime_embedding._get_sentence_transformer_model",
        lambda *_args: SentenceTransformerStub(),
    )

    status = verify_embedding_runtime(
        Settings(
            embedding_backend="sentence_transformer",
            embedding_model_name=BGE_SMALL_EN_V1_5_MODEL,
            embedding_dimensions=BGE_SMALL_EN_V1_5_DIMENSIONS,
            embedding_device="rocm",
            embedding_device_policy="auto",
        )
    )

    assert status["effective_backend"] == "sentence_transformer"
    assert status["effective_device"] == "cuda"
    assert captured["device"] == "cuda"


def test_verify_embedding_runtime_falls_back_to_onnx_cpu_when_metal_provider_is_missing(
    monkeypatch,
) -> None:
    class FastEmbedStub:
        def embed(self, texts):
            return [[0.125] * BGE_SMALL_EN_V1_5_DIMENSIONS for _ in texts]

    monkeypatch.setattr(
        "context_service.pipeline.runtime_embedding._get_onnx_available_providers",
        lambda: ("CPUExecutionProvider",),
    )
    monkeypatch.setattr(
        "context_service.pipeline.runtime_embedding._get_fastembed_model",
        lambda *_args: FastEmbedStub(),
    )

    status = verify_embedding_runtime(
        Settings(
            embedding_backend="onnx",
            embedding_model_name=BGE_SMALL_EN_V1_5_MODEL,
            embedding_dimensions=BGE_SMALL_EN_V1_5_DIMENSIONS,
            embedding_device="mps",
            embedding_device_policy="auto",
        )
    )

    assert status["configured_backend"] == "onnx"
    assert status["effective_backend"] == "onnx"
    assert status["effective_device"] == "cpu"
    assert status["warnings"]


def test_verify_embedding_runtime_rejects_invalid_device_string() -> None:
    with pytest.raises(RuntimeError, match="embedding_device must be one of"):
        verify_embedding_runtime(
            Settings(
                embedding_backend="onnx",
                embedding_model_name=BGE_SMALL_EN_V1_5_MODEL,
                embedding_dimensions=BGE_SMALL_EN_V1_5_DIMENSIONS,
                embedding_device="banana",
            )
        )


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


def test_embed_query_text_runtime_requires_remote_http_url() -> None:
    with pytest.raises(RuntimeError, match="embedding_remote_url is required"):
        embed_query_text_runtime(
            "stable hashing",
            settings=Settings(
                embedding_backend="remote_http",
                embedding_dimensions=BGE_SMALL_EN_V1_5_DIMENSIONS,
                embedding_model_name=BGE_SMALL_EN_V1_5_MODEL,
                embedding_query_prefix="Represent this sentence for searching relevant passages: ",
                embedding_remote_url=None,
            ),
        )
