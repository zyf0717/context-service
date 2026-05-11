# context-service

A reusable Python-based context service for project-scoped retrieval, citation, and RAG workflows.

Each instance is intended to serve one project or knowledge domain. Documents and structured records are ingested from supported sources, normalized into a common format, chunked, embedded, and indexed in a project-scoped Postgres database with `pgvector`.

This repository is an infrastructure module rather than a single chatbot application. It owns the service/runtime contract and the persisted retrieval model.

## What This Repo Is

- FastAPI retrieval service
- Typer operational CLI
- Postgres + `pgvector` persistence contract
- Alembic-managed schema lifecycle
- citation/provenance-preserving retrieval surface
- native Python and local Compose developer runtime

## Quickstart

1. create the project environment from `environment.yml` or install the package into your preferred Python environment
2. install the package shape you need:
   - `pip install .` for the default CPU-first ONNX semantic runtime
   - `pip install '.[sentence-transformers]'` for the optional heavier local/GPU sentence-transformers path
3. set `CONTEXT_SERVICE_DATABASE_URL`
4. optionally set `CONTEXT_SERVICE_DATABASE_ADMIN_URL`
5. for semantic retrieval in constrained deployments, set `CONTEXT_SERVICE_EMBEDDING_BACKEND=remote_http` and `CONTEXT_SERVICE_EMBEDDING_REMOTE_URL=<embedding-service-url>`
6. run `context-service db init`
7. run `context-service serve`
8. call `POST /api/retrieve` or use `context-service ingest-local-file <path>`

Local ingestion supports:

- plain text: `.txt`, `.md`, `.markdown`
- document readers via LlamaIndex: `.pdf`, `.pptx`, `.docx`

`context-service ingest-local-file` accepts either a single file or a directory. Directory ingestion is recursive and ingests supported files in nested subfolders.

Default runtime:

- API host `0.0.0.0`
- API port `8100`
- default semantic backend `onnx`
- default device `cpu`
- default device policy `forbid`
- semantic baseline model `BAAI/bge-small-en-v1.5`
- persisted vector shape `vector(384)`
- default retrieval query `stable content hashing`

Hashing is test-only. For deterministic DB-backed tests, set:

- `CONTEXT_SERVICE_EMBEDDING_BACKEND=hashing`
- `CONTEXT_SERVICE_EMBEDDING_MODEL_NAME=hashing-v1`
- `CONTEXT_SERVICE_EMBEDDING_DIMENSIONS=384`

Container variants can be built from the same Dockerfile:

- `docker build -t context-service:core .`
- `docker build --build-arg CONTEXT_SERVICE_INSTALL_EXTRAS=sentence-transformers -t context-service:torch .`

## Docs

- [Runtime](docs/runtime.md)
- [Database](docs/database.md)
- [Deployment](docs/deployment.md)
- [Architecture](docs/architecture.md)
- [Roadmap](docs/roadmap.md)

## Repo Boundary

Custom / owned in this repo:

- FastAPI service
- Typer CLI
- settings/config precedence
- DB schema
- Alembic migrations
- `pgvector` lifecycle
- `SourceFile` / `Document` / `Chunk` / `Embedding` entities
- citation/provenance model
- retrieval response schema
- Docker/runtime contract
- tests

Borrowed from LlamaIndex where it is the better fit:

- file readers
- document parsers
- node parsers/chunkers
- metadata extraction
- optional reranking
- optional eval utilities

## Runtime Shape

The service can be run in two practical modes:

- native Python against a reachable Postgres instance
- local Docker Compose for repeatable development and integration testing

Runtime surfaces such as `context-service serve` and `uvicorn context_service.api.main:app` are verification-only. They do not create databases, install extensions, or run migrations. That work stays behind explicit DB lifecycle commands.

## Common Commands

Ingest one file:

```bash
context-service ingest-local-file path/to/document.md
```

Ingest a directory recursively:

```bash
context-service ingest-local-file src/context_service/examples
```

Query with the default retrieval prompt:

```bash
context-service query-similar
```

Override the query explicitly:

```bash
context-service query-similar --query "generic company overview" --limit 5
```

Query over HTTP:

```bash
curl -X POST http://localhost:8100/api/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "stable content hashing", "limit": 5}'
```

## Live BGE E2E

Run the live Postgres + BGE verification with the default query:

```bash
RUN_BGE_LIVE_DB_E2E=1 \
conda run -n context-service \
python -m pytest tests/test_live_postgres_bge_e2e.py -q
```

Override the retrieval query for that pytest workflow:

```bash
RUN_BGE_LIVE_DB_E2E=1 \
conda run -n context-service \
python -m pytest tests/test_live_postgres_bge_e2e.py -q \
  --bge-query "generic company overview"
```

Optional heavier local/GPU sentence-transformers path:

```bash
CONTEXT_SERVICE_EMBEDDING_BACKEND=sentence_transformer
CONTEXT_SERVICE_EMBEDDING_DEVICE=cuda
CONTEXT_SERVICE_EMBEDDING_DEVICE_POLICY=require
```

If a GPU/MPS/ROCm request fails runtime preflight, the service logs a warning and degrades to `onnx` on `cpu`.
