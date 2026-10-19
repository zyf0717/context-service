from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from typing import TYPE_CHECKING
from typing import Literal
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


DevicePolicy = Literal["require", "auto", "forbid"]
RuntimeBackend = Literal["hashing", "remote_http", "onnx", "sentence_transformer"]
RuntimeKind = Literal["none", "onnx", "sentence_transformer"]
AcceleratorKind = Literal["cpu", "cuda", "rocm", "mps"]
_ONNX_PROVIDER_BY_ACCELERATOR = {
    "cuda": "CUDAExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "mps": "CoreMLExecutionProvider",
}
_RUNTIME_PREFLIGHT_TEXT = "Embedding runtime preflight."


@dataclass(frozen=True, slots=True)
class _EmbeddingDeviceRequest:
    raw: str
    kind: AcceleratorKind
    index: int | None

    @property
    def is_accelerator(self) -> bool:
        return self.kind != "cpu"

    @property
    def runtime_device(self) -> str:
        if self.kind == "cpu":
            return "cpu"
        if self.kind == "mps":
            return "mps"
        if self.index is None:
            return "cuda"
        return f"cuda:{self.index}"

    @property
    def display_name(self) -> str:
        if self.kind == "cpu":
            return "cpu"
        if self.kind == "mps":
            return "mps"
        if self.index is None:
            return self.kind
        return f"{self.kind}:{self.index}"


@dataclass(frozen=True, slots=True)
class EmbeddingRuntimeResolution:
    configured_backend: RuntimeBackend
    effective_backend: RuntimeBackend
    requested_device: str
    effective_device: str
    device_policy: DevicePolicy
    runtime_kind: RuntimeKind
    providers: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "configured_backend": self.configured_backend,
            "effective_backend": self.effective_backend,
            "requested_device": self.requested_device,
            "effective_device": self.effective_device,
            "device_policy": self.device_policy,
            "runtime_kind": self.runtime_kind,
            "providers": list(self.providers),
            "warnings": list(self.warnings),
        }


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
    resolution = _resolve_embedding_runtime(settings)

    if resolution.effective_backend == "remote_http":
        return _embed_texts_via_remote_http(texts, settings=settings, input_type=input_type)

    if resolution.effective_backend == "onnx":
        model = _get_fastembed_model(
            settings.embedding_model_name,
            resolution.effective_device,
            settings.embedding_cache_directory,
            resolution.providers or None,
        )
        return list(model.embed(texts))

    if resolution.effective_backend == "sentence_transformer":
        model = _get_sentence_transformer_model(
            settings.embedding_model_name,
            resolution.effective_device,
            settings.embedding_cache_directory,
        )
        return model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    raise ValueError(f"Unsupported embedding backend: {resolution.effective_backend!r}.")


def verify_embedding_runtime(settings: Settings) -> dict[str, object]:
    validate_runtime_embedding_configuration(
        embedding_backend=settings.embedding_backend,
        embedding_model_name=settings.embedding_model_name,
        embedding_dimensions=settings.embedding_dimensions,
    )
    return _resolve_embedding_runtime(settings).to_dict()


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
def _get_fastembed_model(
    model_name: str,
    device: str,
    cache_directory: str | None,
    providers: tuple[str, ...] | None = None,
    threads: int | None = None,
):
    try:
        from fastembed import TextEmbedding
    except ImportError as exc:
        raise RuntimeError("fastembed is required for the onnx embedding backend.") from exc

    model_kwargs: dict[str, object] = {
        "model_name": model_name,
    }
    if cache_directory:
        model_kwargs["cache_dir"] = cache_directory

    if providers:
        model_kwargs["providers"] = list(providers)
    if threads is not None:
        model_kwargs["threads"] = threads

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
    embeddings = []
    for start in range(0, len(texts), 8):
        embeddings.extend(
            _embed_remote_batch(texts[start:start + 8], settings=settings, input_type=input_type)
        )
    return embeddings


def _embed_remote_batch(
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


def clear_runtime_embedding_caches() -> None:
    _resolve_embedding_runtime_cached.cache_clear()
    _get_sentence_transformer_model.cache_clear()
    _get_fastembed_model.cache_clear()


def _resolve_embedding_runtime(settings: Settings) -> EmbeddingRuntimeResolution:
    return _resolve_embedding_runtime_cached(
        settings.embedding_backend,
        settings.embedding_model_name,
        settings.embedding_dimensions,
        settings.embedding_device,
        settings.embedding_device_policy,
        settings.embedding_cache_directory,
    )


@lru_cache(maxsize=16)
def _resolve_embedding_runtime_cached(
    embedding_backend: RuntimeBackend,
    embedding_model_name: str,
    embedding_dimensions: int,
    embedding_device: str,
    embedding_device_policy: DevicePolicy,
    embedding_cache_directory: str | None,
) -> EmbeddingRuntimeResolution:
    request = _parse_embedding_device_request(embedding_device)
    if embedding_backend in {"hashing", "remote_http"}:
        return EmbeddingRuntimeResolution(
            configured_backend=embedding_backend,
            effective_backend=embedding_backend,
            requested_device=request.display_name,
            effective_device="cpu",
            device_policy=embedding_device_policy,
            runtime_kind="none",
        )

    if request.is_accelerator and embedding_device_policy == "forbid":
        return _resolve_onnx_cpu_fallback(
            embedding_backend=embedding_backend,
            embedding_model_name=embedding_model_name,
            embedding_dimensions=embedding_dimensions,
            embedding_cache_directory=embedding_cache_directory,
            embedding_device_policy=embedding_device_policy,
            requested_device=request.display_name,
            reason=(
                f"Accelerator request '{request.display_name}' is disabled by "
                "embedding_device_policy='forbid'. Falling back to onnx/cpu."
            ),
        )

    try:
        if embedding_backend == "onnx":
            return _preflight_onnx_runtime(
                embedding_backend=embedding_backend,
                embedding_model_name=embedding_model_name,
                embedding_dimensions=embedding_dimensions,
                request=request,
                embedding_device_policy=embedding_device_policy,
                embedding_cache_directory=embedding_cache_directory,
            )
        if embedding_backend == "sentence_transformer":
            return _preflight_sentence_transformer_runtime(
                embedding_model_name=embedding_model_name,
                embedding_dimensions=embedding_dimensions,
                request=request,
                embedding_device_policy=embedding_device_policy,
                embedding_cache_directory=embedding_cache_directory,
            )
    except RuntimeError as exc:
        if request.is_accelerator:
            return _resolve_onnx_cpu_fallback(
                embedding_backend=embedding_backend,
                embedding_model_name=embedding_model_name,
                embedding_dimensions=embedding_dimensions,
                embedding_cache_directory=embedding_cache_directory,
                embedding_device_policy=embedding_device_policy,
                requested_device=request.display_name,
                reason=(
                    f"Accelerator request '{request.display_name}' for backend "
                    f"'{embedding_backend}' failed runtime preflight: {exc}. "
                    "Falling back to onnx/cpu."
                ),
            )
        raise

    raise ValueError(f"Unsupported embedding backend: {embedding_backend!r}.")


def _resolve_onnx_cpu_fallback(
    *,
    embedding_backend: RuntimeBackend,
    embedding_model_name: str,
    embedding_dimensions: int,
    embedding_cache_directory: str | None,
    embedding_device_policy: DevicePolicy,
    requested_device: str,
    reason: str,
) -> EmbeddingRuntimeResolution:
    try:
        resolution = _preflight_onnx_runtime(
            embedding_backend="onnx",
            embedding_model_name=embedding_model_name,
            embedding_dimensions=embedding_dimensions,
            request=_EmbeddingDeviceRequest(raw="cpu", kind="cpu", index=None),
            embedding_device_policy=embedding_device_policy,
            embedding_cache_directory=embedding_cache_directory,
        )
    except RuntimeError as exc:
        raise RuntimeError(f"{reason} ONNX CPU fallback also failed: {exc}.") from exc

    return EmbeddingRuntimeResolution(
        configured_backend=embedding_backend,
        effective_backend=resolution.effective_backend,
        requested_device=requested_device,
        effective_device=resolution.effective_device,
        device_policy=embedding_device_policy,
        runtime_kind=resolution.runtime_kind,
        providers=resolution.providers,
        warnings=(reason,),
    )


def _preflight_sentence_transformer_runtime(
    *,
    embedding_model_name: str,
    embedding_dimensions: int,
    request: _EmbeddingDeviceRequest,
    embedding_device_policy: DevicePolicy,
    embedding_cache_directory: str | None,
) -> EmbeddingRuntimeResolution:
    torch = _import_torch()
    _verify_torch_device_available(torch, request)
    model = _get_sentence_transformer_model(
        embedding_model_name,
        request.runtime_device,
        embedding_cache_directory,
    )
    values = model.encode(
        [_RUNTIME_PREFLIGHT_TEXT],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    _coerce_embedding_values(values[0], embedding_dimensions)
    return EmbeddingRuntimeResolution(
        configured_backend="sentence_transformer",
        effective_backend="sentence_transformer",
        requested_device=request.display_name,
        effective_device=request.runtime_device,
        device_policy=embedding_device_policy,
        runtime_kind="sentence_transformer",
    )


def _preflight_onnx_runtime(
    *,
    embedding_backend: RuntimeBackend,
    embedding_model_name: str,
    embedding_dimensions: int,
    request: _EmbeddingDeviceRequest,
    embedding_device_policy: DevicePolicy,
    embedding_cache_directory: str | None,
) -> EmbeddingRuntimeResolution:
    providers = _resolve_onnx_providers(request)
    model = _get_fastembed_model(
        embedding_model_name,
        request.runtime_device,
        embedding_cache_directory,
        providers,
    )
    values = list(model.embed([_RUNTIME_PREFLIGHT_TEXT]))
    _coerce_embedding_values(values[0], embedding_dimensions)
    return EmbeddingRuntimeResolution(
        configured_backend=embedding_backend,
        effective_backend="onnx",
        requested_device=request.display_name,
        effective_device="cpu" if request.kind == "cpu" else request.display_name,
        device_policy=embedding_device_policy,
        runtime_kind="onnx",
        providers=providers,
    )


def _resolve_onnx_providers(request: _EmbeddingDeviceRequest) -> tuple[str, ...]:
    if request.kind == "cpu":
        return ("CPUExecutionProvider",)
    if request.kind in {"cuda", "rocm"} and request.index not in {None, 0}:
        raise RuntimeError(
            "onnx accelerator selection currently supports only the default device; "
            f"got '{request.display_name}'."
        )

    provider = _ONNX_PROVIDER_BY_ACCELERATOR[request.kind]
    available_providers = _get_onnx_available_providers()
    if provider not in available_providers:
        raise RuntimeError(
            f"{provider} is not available in this onnxruntime build. "
            f"Available providers: {', '.join(available_providers) or 'none'}."
        )
    return (provider,)


def _get_onnx_available_providers() -> tuple[str, ...]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("onnxruntime is required for the onnx embedding backend.") from exc
    return tuple(ort.get_available_providers())


def _import_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "torch is required for the sentence_transformer embedding backend."
        ) from exc
    return torch


def _verify_torch_device_available(torch, request: _EmbeddingDeviceRequest) -> None:
    if request.kind == "cpu":
        return
    if request.kind == "mps":
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            built = bool(mps_backend and hasattr(mps_backend, "is_built") and mps_backend.is_built())
            raise RuntimeError(
                "PyTorch Metal/MPS is not available"
                + ("; MPS support is not built into this torch install." if not built else ".")
            )
        torch.zeros(1, device="mps")
        return

    if not hasattr(torch, "cuda") or not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA runtime is not available.")

    if request.kind == "cuda" and getattr(torch.version, "cuda", None) is None:
        raise RuntimeError("PyTorch was not built with CUDA support.")
    if request.kind == "rocm" and getattr(torch.version, "hip", None) is None:
        raise RuntimeError("PyTorch was not built with ROCm/HIP support.")

    device_count = torch.cuda.device_count()
    device_index = request.index or 0
    if device_count <= device_index:
        raise RuntimeError(
            f"Requested device '{request.display_name}' is not visible; "
            f"torch reports {device_count} accelerator device(s)."
        )
    torch.zeros(1, device=request.runtime_device)


def _parse_embedding_device_request(device: str) -> _EmbeddingDeviceRequest:
    normalized = device.strip().casefold()
    if normalized in {"", "cpu"}:
        return _EmbeddingDeviceRequest(raw=device or "cpu", kind="cpu", index=None)
    if normalized in {"mps", "metal"}:
        return _EmbeddingDeviceRequest(raw=device, kind="mps", index=None)
    if normalized in {"gpu", "cuda"}:
        return _EmbeddingDeviceRequest(raw=device, kind="cuda", index=None)
    if normalized in {"rocm", "hip"}:
        return _EmbeddingDeviceRequest(raw=device, kind="rocm", index=None)
    if ":" in normalized:
        device_type, raw_index = normalized.split(":", maxsplit=1)
        if device_type not in {"cuda", "rocm", "hip"} or not raw_index.isdigit():
            raise RuntimeError(
                "embedding_device must be one of: cpu, cuda, cuda:N, mps, metal, rocm, rocm:N, hip, hip:N."
            )
        kind: AcceleratorKind = "cuda" if device_type == "cuda" else "rocm"
        return _EmbeddingDeviceRequest(raw=device, kind=kind, index=int(raw_index))
    raise RuntimeError(
        "embedding_device must be one of: cpu, cuda, cuda:N, mps, metal, rocm, rocm:N, hip, hip:N."
    )


def get_hashing_backend_settings(*, dimensions: int) -> dict[str, object]:
    return {
        "embedding_backend": "hashing",
        "embedding_dimensions": dimensions,
        "embedding_model_name": HASHING_EMBEDDING_MODEL,
        "embedding_query_prefix": "",
    }
