from __future__ import annotations

from functools import lru_cache
import json
import os
from typing import TYPE_CHECKING
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import Request
from urllib.request import urlopen

from context_service.pipeline.chunking import ChunkDraft
from context_service.pipeline.embedding import BGE_SMALL_EN_V1_5_MODEL
from context_service.pipeline.embedding import BGE_SMALL_EN_V1_5_QUERY_PREFIX
from context_service.pipeline.embedding import ChunkEmbeddingDraft
from context_service.pipeline.embedding import HASHING_EMBEDDING_MODEL
from context_service.pipeline.embedding import QueryEmbedding
from context_service.pipeline.embedding import embed_chunk_drafts
from context_service.pipeline.embedding import embed_query_text
from context_service.pipeline.embedding import validate_query_embedding
from context_service.pipeline.embedding import validate_runtime_embedding_configuration

if TYPE_CHECKING:
    from context_service.config.settings import Settings


def embed_chunk_drafts_runtime(
    chunk_drafts: list[ChunkDraft],
    *,
    settings: Settings,
) -> list[ChunkEmbeddingDraft]:
    validate_runtime_embedding_configuration(
        embedding_backend=settings.embedding_backend,
        embedding_model_name=settings.embedding_model_name,
        embedding_dimensions=settings.embedding_dimensions,
    )
    if not chunk_drafts:
        return []

    if settings.embedding_backend == "hashing":
        return embed_chunk_drafts(
            chunk_drafts,
            embedding_model=settings.embedding_model_name,
            dimensions=settings.embedding_dimensions,
        )

    encoded = _embed_texts_runtime(
        [chunk_draft.content for chunk_draft in chunk_drafts],
        settings=settings,
        input_type="passage",
    )

    return [
        ChunkEmbeddingDraft(
            chunk_index=chunk_draft.chunk_index,
            citation_label=chunk_draft.citation_label,
            embedding_model=settings.embedding_model_name,
            dimensions=settings.embedding_dimensions,
            embedding_values=_coerce_embedding_values(encoded[index], settings.embedding_dimensions),
        )
        for index, chunk_draft in enumerate(chunk_drafts)
    ]


def embed_query_text_runtime(
    query_text: str,
    *,
    settings: Settings,
) -> QueryEmbedding:
    validate_runtime_embedding_configuration(
        embedding_backend=settings.embedding_backend,
        embedding_model_name=settings.embedding_model_name,
        embedding_dimensions=settings.embedding_dimensions,
    )
    if settings.embedding_backend == "hashing":
        query_embedding = embed_query_text(
            query_text,
            embedding_model=settings.embedding_model_name,
            dimensions=settings.embedding_dimensions,
        )
        validate_query_embedding(
            query_embedding,
            embedding_model=settings.embedding_model_name,
            dimensions=settings.embedding_dimensions,
        )
        return query_embedding

    encoded = _embed_texts_runtime(
        [_prepare_query_text(query_text, settings)],
        settings=settings,
        input_type="query",
    )
    query_embedding = QueryEmbedding(
        embedding_model=settings.embedding_model_name,
        dimensions=settings.embedding_dimensions,
        embedding_values=_coerce_embedding_values(encoded[0], settings.embedding_dimensions),
    )
    validate_query_embedding(
        query_embedding,
        embedding_model=settings.embedding_model_name,
        dimensions=settings.embedding_dimensions,
    )
    return query_embedding


def _embed_texts_runtime(
    texts: list[str],
    *,
    settings: Settings,
    input_type: str,
) -> list[object]:
    if settings.embedding_backend == "remote_http":
        return _embed_texts_via_remote_http(texts, settings=settings, input_type=input_type)

    if settings.embedding_backend == "onnx":
        model = _get_fastembed_model(
            settings.embedding_model_name,
            settings.embedding_device,
            settings.embedding_cache_directory,
        )
        return list(model.embed(texts))

    if settings.embedding_backend == "sentence_transformer":
        model = _get_sentence_transformer_model(
            settings.embedding_model_name,
            settings.embedding_device,
            settings.embedding_cache_directory,
        )
        return model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    raise ValueError(f"Unsupported embedding backend: {settings.embedding_backend!r}.")


@lru_cache(maxsize=4)
def _get_sentence_transformer_model(model_name: str, device: str, cache_directory: str | None):
    _configure_huggingface_download_behavior()

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required for the sentence_transformer embedding backend."
        ) from exc

    # Pre-download model files with explicit progress and timeout control
    _ensure_model_downloaded(model_name, cache_directory)

    return SentenceTransformer(
        model_name,
        cache_folder=cache_directory or None,
        device=device,
        trust_remote_code=False,
    )


@lru_cache(maxsize=4)
def _get_fastembed_model(model_name: str, device: str, cache_directory: str | None):
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise RuntimeError("fastembed is required for the onnx embedding backend.") from exc

    model_kwargs: dict[str, object] = {
        "model_name": model_name,
    }
    if cache_directory:
        model_kwargs["cache_dir"] = cache_directory

    providers = _get_onnx_execution_providers(device)
    if providers:
        model_kwargs["providers"] = providers

    return TextEmbedding(**model_kwargs)


def _configure_huggingface_download_behavior() -> None:
    # `hf_xet` currently emits deprecation warnings on download in the pinned hub stack.
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    try:
        from huggingface_hub import constants as hub_constants
    except ImportError:
        return

    hub_constants.HF_HUB_DISABLE_XET = True


def _ensure_model_downloaded(model_name: str, cache_directory: str | None) -> None:
    """Explicitly download model files if not already cached."""
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import HfHubHTTPError
    except ImportError:
        # If huggingface_hub is not available, let SentenceTransformer handle it
        return

    try:
        print(f"Checking cache for {model_name}...")
        snapshot_download(
            repo_id=model_name,
            cache_dir=cache_directory,
            local_files_only=True,  # First try to use local cache only
        )
        print(f"Model {model_name} found in cache")
    except (FileNotFoundError, HfHubHTTPError):
        # Model not in cache, download it with progress
        print(f"Downloading {model_name}...")
        snapshot_download(
            repo_id=model_name,
            cache_dir=cache_directory,
            local_files_only=False,
        )
        print(f"Model {model_name} downloaded successfully")


def _prepare_query_text(query_text: str, settings: Settings) -> str:
    prefix = settings.embedding_query_prefix
    if not prefix:
        if settings.embedding_model_name == BGE_SMALL_EN_V1_5_MODEL:
            prefix = BGE_SMALL_EN_V1_5_QUERY_PREFIX
        else:
            return query_text

    return f"{prefix}{query_text}" if prefix.endswith(" ") else f"{prefix} {query_text}"


def _coerce_embedding_values(values: object, expected_dimensions: int) -> list[float]:
    if hasattr(values, "tolist"):
        normalized = values.tolist()
    else:
        normalized = list(values)

    coerced = [float(value) for value in normalized]
    if len(coerced) != expected_dimensions:
        raise RuntimeError(
            f"Embedding backend returned {len(coerced)} dimensions; expected {expected_dimensions}."
        )
    return coerced


def _embed_texts_via_remote_http(
    texts: list[str],
    *,
    settings: Settings,
    input_type: str,
) -> list[object]:
    if not settings.embedding_remote_url:
        raise RuntimeError(
            "embedding_remote_url is required for the remote_http embedding backend."
        )

    request_payload = json.dumps(
        {
            "texts": texts,
            "model_name": settings.embedding_model_name,
            "dimensions": settings.embedding_dimensions,
            "input_type": input_type,
            "normalize": True,
        }
    ).encode("utf-8")
    request = Request(
        settings.embedding_remote_url,
        data=request_payload,
        headers=_build_remote_http_headers(settings),
        method="POST",
    )

    try:
        with urlopen(request, timeout=settings.embedding_remote_timeout_seconds) as response:
            response_body = response.read()
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            "Remote embedding backend request failed with HTTP "
            f"{exc.code}: {detail or exc.reason}."
        ) from exc
    except URLError as exc:
        raise RuntimeError(
            "Remote embedding backend request failed: "
            f"{exc.reason}."
        ) from exc

    try:
        response_payload = json.loads(response_body)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Remote embedding backend returned invalid JSON.") from exc

    embeddings = response_payload.get("embeddings")
    if not isinstance(embeddings, list):
        raise RuntimeError("Remote embedding backend response must contain an 'embeddings' list.")
    if len(embeddings) != len(texts):
        raise RuntimeError(
            "Remote embedding backend returned an unexpected embedding count: "
            f"expected {len(texts)}, got {len(embeddings)}."
        )
    return embeddings


def _build_remote_http_headers(settings: Settings) -> dict[str, str]:
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "context-service/0.1.0",
    }
    if settings.embedding_remote_bearer_token:
        headers["Authorization"] = f"Bearer {settings.embedding_remote_bearer_token}"
    return headers


def _get_onnx_execution_providers(device: str) -> list[str] | None:
    normalized_device = device.strip().casefold()
    if normalized_device in {"", "cpu"}:
        return None
    if normalized_device in {"gpu"} or normalized_device.startswith("cuda"):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return None


def get_hashing_backend_settings(*, dimensions: int) -> dict[str, object]:
    return {
        "embedding_backend": "hashing",
        "embedding_dimensions": dimensions,
        "embedding_model_name": HASHING_EMBEDDING_MODEL,
        "embedding_query_prefix": "",
    }
