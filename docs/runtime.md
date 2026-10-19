# Runtime

`context-service` can be run as a native Python process or against local Docker Compose dependencies.

## Runtime Contract

Primary entrypoints:

- `context-service serve`
- `context-service serve-embeddings` (independent model API; no Postgres required)
- `uvicorn context_service.api.main:app`

Supporting CLI commands:

- `context-service db init`
- `context-service db upgrade`
- `context-service db ping`
- `context-service ingest-local-file <path>`
- `context-service query-similar "<query>"`
- `context-service show-config`

Runtime surfaces are verification-only. They may fail startup when the configured database is not ready, but they do not create databases, install extensions, or run migrations.

## Configuration

Non-sensitive defaults live in `config.yaml`.

Use environment variables or `.env` for secrets, connection strings, and deployment-specific overrides such as `CONTEXT_SERVICE_DATABASE_URL`.

Settings values resolve in this order:

1. explicit `Settings(...)` constructor values
2. process `CONTEXT_SERVICE_*` environment variables
3. `.env`
4. the selected YAML config file
5. in-code defaults

YAML file selection is separate from value precedence:

1. `CONTEXT_SERVICE_CONFIG_PATH` in the process environment, if set
2. repo-default `config.yaml`

`.env` can override values from the selected YAML file, but it does not select a different YAML file.

## Native Python

Typical native components:

- a Python environment from `environment.yml` or equivalent packaging install
- a FastAPI application
- CLI ingestion and maintenance commands
- Alembic migrations
- a local or remote Postgres database with `pgvector`

Default API binding:

- host `0.0.0.0`
- port `8100`

Minimal native workflow:

1. review `config.yaml`
2. install the package shape you need: `pip install .` for the default ONNX path, or `pip install '.[sentence-transformers]'` for the heavier PyTorch path
3. set `CONTEXT_SERVICE_DATABASE_URL`
4. optionally set `CONTEXT_SERVICE_DATABASE_ADMIN_URL`
5. optionally override runtime settings via `CONTEXT_SERVICE_*`
6. run `context-service db init`
7. run `context-service serve-embeddings` in a separate terminal, then `context-service serve`

## Native Development Split

1. run Postgres however you prefer
2. point `CONTEXT_SERVICE_DATABASE_URL` at that database
3. choose runtime embeddings
4. run `context-service db init`
5. run `context-service serve --host 0.0.0.0 --port 8100`

Embedding modes:

- default path: `remote_http` at `http://127.0.0.1:8102/embed`, served by `context-service serve-embeddings`
- optional in-process semantic path: set `CONTEXT_SERVICE_EMBEDDING_BACKEND=onnx`, `CONTEXT_SERVICE_EMBEDDING_DEVICE=cpu`, and `CONTEXT_SERVICE_EMBEDDING_DEVICE_POLICY=forbid`
- optional heavier local/GPU path: install `.[sentence-transformers]`, set `CONTEXT_SERVICE_EMBEDDING_BACKEND=sentence_transformer`, choose `CONTEXT_SERVICE_EMBEDDING_DEVICE` such as `cuda`, `mps`, or `rocm`, and usually set `CONTEXT_SERVICE_EMBEDDING_DEVICE_POLICY=require`
- deterministic test-only scaffold: set `CONTEXT_SERVICE_EMBEDDING_BACKEND=hashing`, `CONTEXT_SERVICE_EMBEDDING_MODEL_NAME=hashing-v1`, and `CONTEXT_SERVICE_EMBEDDING_DIMENSIONS=384`

Local embedding runtimes run a startup preflight. The service uses PyTorch as the truth source for `sentence_transformer` devices and ONNX Runtime providers as the truth source for `onnx`. If an accelerator request fails preflight, the service logs a warning and falls back to `onnx` on `cpu`.

`remote_http` request contract:

- method: `POST`
- request JSON: `{"texts": [...], "model_name": "BAAI/bge-small-en-v1.5", "dimensions": 384, "input_type": "query|passage", "normalize": true}`
- response JSON: `{"embeddings": [[...], ...]}`

## Standalone Model API

The model process is independent of retrieval, databases, schemas, and ingestion.
It always serves the configured BGE-small model through the existing ONNX CPU
runtime. It loads and probes the model once at startup, uses two inference threads
by default, and serializes inference to avoid CPU oversubscription. No PyTorch
installation is needed. First startup downloads model files if they are not cached.

```bash
conda run --no-capture-output -n context-service context-service serve-embeddings
```

Native binding defaults to `127.0.0.1:8102`; use `--host` and `--port` to override.
`CONTEXT_SERVICE_EMBEDDING_SERVER_PORT` and
`CONTEXT_SERVICE_EMBEDDING_SERVER_THREADS` control the default port and ONNX thread
count. The existing `CONTEXT_SERVICE_EMBEDDING_CACHE_DIRECTORY` selects the model
cache. The model process does not use `embedding_backend` or `embedding_remote_url`:
those select how retrieval clients obtain embeddings.

Any repository can use the API with its own HTTP client:

```bash
curl http://127.0.0.1:8102/health
curl http://127.0.0.1:8102/info
curl http://127.0.0.1:8102/embed \
  -H 'Content-Type: application/json' \
  -d '{"texts":["Workers need shade during extreme heat."]}'
```

`GET /info` reports model name, dimensions, backend, device, and input/batch limits.
`POST /embed` returns `model_name`, `dimensions`, and an ordered `embeddings` array
of normalized 384-dimensional vectors. It accepts up to eight nonblank strings.
Inputs exceeding 512 tokens, including special tokens, receive HTTP 422; callers
must chunk longer documents. Model/dimension mismatches receive HTTP 409.
Optional `model_name`, `dimensions`, `input_type` (`passage` or `query`), and
`normalize: true` preserve the existing `remote_http` request contract.

Text is encoded exactly as supplied. `input_type` does not add an instruction:
the context-service retrieval client already prepares query instructions, while
article-to-article comparisons should supply plain text on both sides. Retrieval
clients now split large chunk batches into requests of at most eight texts. They
propagate HTTP failures rather than silently switching embedding models.

The model process and its cache can be shared across projects; project content
and vector databases remain in their respective clients. Existing in-process
`onnx`, optional `sentence_transformer`, and test-only `hashing` backends remain
available when explicitly selected.

Run real model/HTTP verification without Postgres:

```bash
RUN_EMBEDDING_LIVE_E2E=1 conda run -n context-service pytest tests/test_embedding_service_live.py
```

## BGE Validation

Lowest-friction repo-native validation for `BAAI/bge-small-en-v1.5`:

1. start Compose Postgres with `docker compose up -d db`
2. install the default package shape with ONNX support via `pip install .`
3. that test explicitly selects `embedding_backend: onnx` to verify the local runtime
4. point `CONTEXT_SERVICE_DATABASE_URL` and optionally `CONTEXT_SERVICE_DATABASE_ADMIN_URL` at `localhost:8101`
5. run `bash scripts/run_live_bge_db_e2e.sh`

That script executes `RUN_BGE_LIVE_DB_E2E=1 conda run -n context-service pytest tests/test_live_postgres_bge_e2e.py`.
