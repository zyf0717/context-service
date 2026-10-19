"""Real ONNX inference through a separate native HTTP process, without Postgres."""

import os
import math

import httpx
import pytest

from context_service.config.settings import Settings
from context_service.pipeline import ChunkDraft
from context_service.pipeline.runtime_embedding import (
    _get_fastembed_model,
    embed_chunk_drafts_runtime,
)
from tests.e2e_helpers import REPO_ROOT, get_free_port, run_python_module, wait_for_http


@pytest.mark.skipif(
    os.environ.get("RUN_EMBEDDING_LIVE_E2E") != "1",
    reason="Set RUN_EMBEDDING_LIVE_E2E=1 for real model/HTTP verification.",
)
def test_real_model_service_without_database(tmp_path):
    port = get_free_port()
    cache = str(REPO_ROOT / "tmp" / "models")
    process = run_python_module(
        ["serve-embeddings", "--port", str(port)],
        cwd=REPO_ROOT,
        env_overrides={
            "CONTEXT_SERVICE_EMBEDDING_CACHE_DIRECTORY": cache,
            "CONTEXT_SERVICE_DATABASE_URL": "postgresql+psycopg://none@127.0.0.1:1/none",
        },
        stdout_path=tmp_path / "stdout.log",
        stderr_path=tmp_path / "stderr.log",
    )
    try:
        wait_for_http(f"http://127.0.0.1:{port}/health", timeout_seconds=180)
        settings = Settings(
            embedding_backend="remote_http",
            embedding_remote_url=f"http://127.0.0.1:{port}/embed",
        )
        texts = [
            "Workers need shade and rest breaks during extreme heat.",
            "Currency markets declined during afternoon trading.",
        ]
        drafts = [
            ChunkDraft(i, text, 0, len(text), f"article#{i}")
            for i, text in enumerate(texts)
        ]
        remote = embed_chunk_drafts_runtime(drafts, settings=settings)
        local = _get_fastembed_model(
            settings.embedding_model_name,
            "cpu",
            cache,
            ("CPUExecutionProvider",),
            threads=2,
        )
        reference = list(local.embed(texts))
        for result, expected in zip(remote, reference, strict=True):
            assert len(result.embedding_values) == 384
            assert all(math.isfinite(x) for x in result.embedding_values)
            assert sum(x * x for x in result.embedding_values) == pytest.approx(
                1, abs=1e-6
            )
            assert result.embedding_values == pytest.approx(expected.tolist(), abs=1e-6)
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
            assert client.get("/info").json()["max_input_tokens"] == 512
            assert (
                client.post("/embed", json={"texts": ["heat " * 600]}).status_code
                == 422
            )
    except Exception:
        print((tmp_path / "stderr.log").read_text())
        raise
    finally:
        process.terminate()
        process.wait(timeout=15)
