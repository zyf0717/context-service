# Runtime

`context-service` can be run as a native Python process or against local Docker Compose dependencies.

## Runtime Contract

Primary entrypoints:

- `context-service serve`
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
7. run `context-service serve`

## Native Development Split

1. run Postgres however you prefer
2. point `CONTEXT_SERVICE_DATABASE_URL` at that database
3. choose runtime embeddings
4. run `context-service db init`
5. run `context-service serve --host 0.0.0.0 --port 8100`

Embedding modes:

- preferred constrained production path: set `CONTEXT_SERVICE_EMBEDDING_BACKEND=remote_http` and `CONTEXT_SERVICE_EMBEDDING_REMOTE_URL=<embedding-service-url>`
- local lightweight semantic path: use the default `onnx` backend from `config.yaml`, `CONTEXT_SERVICE_EMBEDDING_DEVICE=cpu`, and `CONTEXT_SERVICE_EMBEDDING_DEVICE_POLICY=forbid`
- optional heavier local/GPU path: install `.[sentence-transformers]`, set `CONTEXT_SERVICE_EMBEDDING_BACKEND=sentence_transformer`, choose `CONTEXT_SERVICE_EMBEDDING_DEVICE` such as `cuda`, `mps`, or `rocm`, and usually set `CONTEXT_SERVICE_EMBEDDING_DEVICE_POLICY=require`
- deterministic test-only scaffold: set `CONTEXT_SERVICE_EMBEDDING_BACKEND=hashing`, `CONTEXT_SERVICE_EMBEDDING_MODEL_NAME=hashing-v1`, and `CONTEXT_SERVICE_EMBEDDING_DIMENSIONS=384`

Local embedding runtimes run a startup preflight. The service uses PyTorch as the truth source for `sentence_transformer` devices and ONNX Runtime providers as the truth source for `onnx`. If an accelerator request fails preflight, the service logs a warning and falls back to `onnx` on `cpu`.

`remote_http` request contract:

- method: `POST`
- request JSON: `{"texts": [...], "model_name": "BAAI/bge-small-en-v1.5", "dimensions": 384, "input_type": "query|passage", "normalize": true}`
- response JSON: `{"embeddings": [[...], ...]}`

## BGE Validation

Lowest-friction repo-native validation for `BAAI/bge-small-en-v1.5`:

1. start Compose Postgres with `docker compose up -d db`
2. install the default package shape with ONNX support via `pip install .`
3. use the default `embedding_backend: onnx` or explicitly set `CONTEXT_SERVICE_EMBEDDING_BACKEND=onnx`
4. point `CONTEXT_SERVICE_DATABASE_URL` and optionally `CONTEXT_SERVICE_DATABASE_ADMIN_URL` at `localhost:8101`
5. run `bash scripts/run_live_bge_db_e2e.sh`

That script executes `RUN_BGE_LIVE_DB_E2E=1 conda run -n context-service pytest tests/test_live_postgres_bge_e2e.py`.
