"""Standalone ONNX model service using the existing remote_http wire contract."""

from contextlib import asynccontextmanager
import math
import threading
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator
from tokenizers import Tokenizer

from context_service.config.settings import Settings, get_settings
from context_service.pipeline.embedding import validate_runtime_embedding_configuration
from context_service.pipeline.runtime_embedding import (
    _coerce_embedding_values,
    _get_fastembed_model,
)

Text = Annotated[str, StringConstraints(min_length=1)]


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texts: Annotated[list[Text], Field(min_length=1, max_length=8)]
    model_name: str | None = None
    dimensions: int | None = Field(default=None, gt=0)
    input_type: Literal["passage", "query"] = "passage"
    normalize: Literal[True] = True

    @field_validator("texts")
    @classmethod
    def readable(cls, texts: list[str]) -> list[str]:
        if any(not text.strip() for text in texts):
            raise ValueError("Inputs must contain non-whitespace text.")
        return texts


class EmbeddingResponse(BaseModel):
    model_name: str
    dimensions: int
    embeddings: list[list[float]]


def create_app(*, settings: Settings | None = None, model=None) -> FastAPI:
    settings = settings or get_settings()
    lock = threading.Lock()
    tokenizer = None
    maximum = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal model, tokenizer, maximum
        validate_runtime_embedding_configuration(
            embedding_backend="onnx",
            embedding_model_name=settings.embedding_model_name,
            embedding_dimensions=settings.embedding_dimensions,
        )
        if model is None:
            model = _get_fastembed_model(
                settings.embedding_model_name,
                "cpu",
                settings.embedding_cache_directory,
                ("CPUExecutionProvider",),
                threads=settings.embedding_server_threads,
            )
        source = model.model.tokenizer
        maximum = source.truncation["max_length"]
        # Validate complete inputs with a copy; leave the inference tokenizer unchanged.
        tokenizer = Tokenizer.from_str(source.to_str())
        tokenizer.no_truncation()
        tokenizer.no_padding()
        probe = list(model.embed(["Embedding service startup check."]))
        _coerce_embedding_values(probe[0], settings.embedding_dimensions)
        yield

    app = FastAPI(title="Embedding model service", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/info")
    def info():
        return {
            "model_name": settings.embedding_model_name,
            "dimensions": settings.embedding_dimensions,
            "backend": "onnx",
            "device": "cpu",
            "max_input_tokens": maximum,
            "max_batch_size": 8,
            "normalized": True,
        }

    @app.post("/embed", response_model=EmbeddingResponse)
    def embed(request: EmbeddingRequest):
        if (
            request.model_name is not None
            and request.model_name != settings.embedding_model_name
            or request.dimensions is not None
            and request.dimensions != settings.embedding_dimensions
        ):
            raise HTTPException(
                409, "Requested model or dimensions do not match this service."
            )
        # Texts are encoded exactly as supplied: query instructions belong to callers.
        with lock:
            encodings = tokenizer.encode_batch(request.texts)
            if any(len(encoding.ids) > maximum for encoding in encodings):
                raise HTTPException(
                    422, f"Input exceeds {maximum} tokens; split it into chunks."
                )
            rows = list(model.embed(request.texts, batch_size=8))
            if len(rows) != len(request.texts):
                raise RuntimeError("Model returned an unexpected embedding count.")
            vectors = []
            for row in rows:
                values = _coerce_embedding_values(row, settings.embedding_dimensions)
                norm = math.sqrt(sum(value * value for value in values))
                if not math.isfinite(norm) or norm == 0:
                    raise RuntimeError("Model returned a non-finite or zero embedding.")
                vectors.append([value / norm for value in values])
        return {
            "model_name": settings.embedding_model_name,
            "dimensions": settings.embedding_dimensions,
            "embeddings": vectors,
        }

    return app


app = create_app()
