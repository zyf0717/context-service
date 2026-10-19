"""Standalone HTTP contract, complete-input validation, and client compatibility."""

import math
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from typer.testing import CliRunner

from context_service.api.embeddings import create_app
from context_service.cli.main import app as cli
from context_service.config.settings import Settings
from context_service.pipeline import ChunkDraft
from context_service.pipeline.runtime_embedding import embed_chunk_drafts_runtime


class Model:
    def __init__(self):
        tokenizer = Tokenizer(
            models.WordLevel({"[UNK]": 0, "heat": 1}, unk_token="[UNK]")
        )
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]",
            special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
        )
        tokenizer.enable_truncation(max_length=8)
        self.model = SimpleNamespace(tokenizer=tokenizer)
        self.calls = []

    def embed(self, texts, **kwargs):
        self.calls.append(list(texts))
        return [[3, 4] + [0] * 382 for _ in texts]


@pytest.fixture
def model_client():
    model = Model()
    # An unreachable database must not prevent model startup or requests.
    settings = Settings(
        database_url="postgresql+psycopg://unreachable@127.0.0.1:1/none"
    )
    with TestClient(create_app(settings=settings, model=model)) as client:
        model.calls.clear()
        yield model, client


def test_service_is_database_independent_and_returns_normalized_vectors(model_client):
    model, client = model_client
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/info").json()
    assert info["dimensions"] == 384 and info["max_input_tokens"] == 8
    assert info["backend"] == "onnx" and info["device"] == "cpu"
    response = client.post("/embed", json={"texts": ["heat", "heat heat"]})
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "BAAI/bge-small-en-v1.5"
    assert body["dimensions"] == 384
    assert len(body["embeddings"]) == 2
    assert body["embeddings"][0][:2] == pytest.approx([0.6, 0.8])
    assert sum(value**2 for value in body["embeddings"][0]) == pytest.approx(1)
    assert model.calls == [["heat", "heat heat"]]


@pytest.mark.parametrize(
    "payload",
    [
        {"texts": []},
        {"texts": [""]},
        {"texts": [" \n"]},
        {"texts": ["heat"] * 9},
        {"texts": ["heat"], "normalize": False},
        {"texts": ["heat"], "input_type": "unsupported"},
    ],
)
def test_invalid_requests_are_rejected_before_inference(model_client, payload):
    model, client = model_client
    assert client.post("/embed", json=payload).status_code == 422
    assert not model.calls


def test_token_boundaries_include_special_tokens_without_silent_truncation(
    model_client,
):
    model, client = model_client
    assert client.post("/embed", json={"texts": ["heat " * 6]}).status_code == 200
    model.calls.clear()
    assert client.post("/embed", json={"texts": ["heat " * 7]}).status_code == 422
    assert not model.calls
    assert model.model.tokenizer.truncation["max_length"] == 8


@pytest.mark.parametrize(
    "override", [{"model_name": "another-model"}, {"dimensions": 1024}]
)
def test_model_identity_mismatch_is_explicit(model_client, override):
    model, client = model_client
    assert (
        client.post("/embed", json={"texts": ["heat"], **override}).status_code == 409
    )
    assert not model.calls


def test_service_encodes_supplied_query_text_without_adding_instructions(model_client):
    model, client = model_client
    assert (
        client.post(
            "/embed", json={"texts": ["heat"], "input_type": "query"}
        ).status_code
        == 200
    )
    assert model.calls == [["heat"]]


@pytest.mark.parametrize("bad", [0.0, float("nan"), float("inf")])
def test_invalid_model_vectors_are_not_returned_as_success(
    model_client, monkeypatch, bad
):
    model, client = model_client
    monkeypatch.setattr(model, "embed", lambda *_args, **_kwargs: [[bad] * 384])
    with pytest.raises(RuntimeError, match="embedding"):
        client.post("/embed", json={"texts": ["heat"]})


def test_remote_client_batches_against_service_contract_in_order(
    model_client, monkeypatch
):
    model, client = model_client
    sizes = []

    class Response:
        def __init__(self, content):
            self.content = content

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return self.content

    def urlopen(request, timeout):
        import json

        payload = json.loads(request.data)
        sizes.append(len(payload["texts"]))
        response = client.post("/embed", json=payload)
        assert response.status_code == 200, response.text
        return Response(response.content)

    monkeypatch.setattr("context_service.pipeline.runtime_embedding.urlopen", urlopen)
    drafts = [ChunkDraft(i, "heat", 0, 4, f"article#{i}") for i in range(17)]
    results = embed_chunk_drafts_runtime(drafts, settings=Settings())
    assert sizes == [8, 8, 1]
    assert [row.chunk_index for row in results] == list(range(17))
    assert all(
        math.isclose(sum(x * x for x in row.embedding_values), 1) for row in results
    )


def test_cli_starts_only_the_model_process_on_its_own_port(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "context_service.cli.main.uvicorn.run",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    result = CliRunner().invoke(cli, ["serve-embeddings"])
    assert result.exit_code == 0, result.output
    assert calls[0][0] == ("context_service.api.embeddings:app",)
    assert calls[0][1]["port"] == 8102
    assert calls[0][1]["host"] == "127.0.0.1"
    assert not calls[0][1].get("reload")
