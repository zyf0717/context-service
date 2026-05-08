from __future__ import annotations

from functools import lru_cache
import os
from typing import TYPE_CHECKING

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

    model = _get_sentence_transformer_model(
        settings.embedding_model_name,
        settings.embedding_device,
        settings.embedding_cache_directory,
    )
    encoded = model.encode(
        [chunk_draft.content for chunk_draft in chunk_drafts],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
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

    model = _get_sentence_transformer_model(
        settings.embedding_model_name,
        settings.embedding_device,
        settings.embedding_cache_directory,
    )
    encoded = model.encode(
        [_prepare_query_text(query_text, settings)],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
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


def get_hashing_backend_settings(*, dimensions: int) -> dict[str, object]:
    return {
        "embedding_backend": "hashing",
        "embedding_dimensions": dimensions,
        "embedding_model_name": HASHING_EMBEDDING_MODEL,
        "embedding_query_prefix": "",
    }
