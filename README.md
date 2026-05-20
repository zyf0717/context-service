# context-service

A reusable Python-based context service for project-scoped retrieval, citation, and RAG workflows.

Each instance is intended to serve one project or knowledge domain. Documents and structured records are ingested from supported sources, normalized into a common format, chunked, embedded, and indexed in a project-scoped Postgres database with `pgvector`.

This repository is an infrastructure module rather than a single chatbot application. It owns the service/runtime contract and the persisted retrieval model.

## Current State

Implemented today:

- local file and directory ingestion through the CLI
- normalized document persistence in Postgres
- chunk generation and embedding generation during ingest
- `pgvector` persistence for chunk embeddings
- vector similarity retrieval over CLI and HTTP
- live-tested native Python and Compose verification paths

Planned expansion:

- user upload surface beyond the local CLI
- raw file or object-store persistence boundary
- background embedding and annotation workers
- entity proposal, review, aliasing, and provenance flows
- lexical and entity-aware indexing
- hybrid retrieval beyond vector similarity alone

## Document Entity Workflow

Status legend:

- `Implemented`: code path exists in the repo today
- `Partial`: adjacent capability exists, but not in the target shape
- `Planned`: not implemented in the repo today

```text
upload document
→ store raw + normalized document
→ chunk document
→ run embedding job and annotation proposal job in parallel
→ user reviews proposed entities
→ platform commits confirmed entities and document links
→ rebuild lexical/entity search index
→ mark document retrieval_ready
→ hybrid retrieval uses vector + lexical + entity-aware retrieval
```

## What This Repo Is Today

- FastAPI retrieval API for vector search
- Typer operational CLI for DB lifecycle, local ingest, and query verification
- Postgres + `pgvector` persistence contract
- Alembic-managed schema lifecycle
- source/document/chunk/embedding persistence model
- citation/provenance-preserving retrieval surface
- native Python and local Compose developer runtime

Not in the repo today:

- HTTP upload endpoint
- raw blob or object-store file persistence
- dedicated worker command for asynchronous ingestion
- entity, alias, and review-task persistence model
- lexical or entity retrieval stack
- review UI

## Quickstart

This quickstart exercises the implemented path: local ingest -> chunk -> embed -> vector retrieve.

1. create the project environment from `environment.yml` or install the package into your preferred Python environment
2. install the package shape you need:
   - `pip install .` for the default CPU-first ONNX semantic runtime
   - `pip install '.[sentence-transformers]'` for the optional heavier local/GPU sentence-transformers path
3. set `CONTEXT_SERVICE_DATABASE_URL`
4. optionally set `CONTEXT_SERVICE_DATABASE_ADMIN_URL`
5. for semantic retrieval in constrained deployments, set `CONTEXT_SERVICE_EMBEDDING_BACKEND=remote_http` and `CONTEXT_SERVICE_EMBEDDING_REMOTE_URL=<embedding-service-url>`
6. run `context-service db init`
7. run `context-service ingest-local-file <path>`
8. query through either `context-service query-similar` or `POST /api/retrieve`

Current ingestion supports:

- plain text: `.txt`, `.md`, `.markdown`
- document readers via LlamaIndex: `.pdf`, `.pptx`, `.docx`

`context-service ingest-local-file` accepts either a single file or a directory. Directory ingestion is recursive and ingests supported files in nested subfolders.

Default runtime settings today:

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

## Planned Expansion

Near-term plans already reflected in `docs/roadmap.md` and `docs/document-entity-workflow.md`:

- split synchronous ingest into clearer service and worker boundaries
- define the raw-file storage contract explicitly, including object-store deployment modes
- add entity proposal and review persistence flows
- rebuild lexical and entity-aware indexes after review commits
- promote retrieval from vector-only ranking to hybrid retrieval

## Docs

- [Runtime](docs/runtime.md)
- [Database](docs/database.md)
- [Deployment](docs/deployment.md)
- [Architecture](docs/architecture.md)
- [Document Entity Workflow](docs/document-entity-workflow.md)
- [Roadmap](docs/roadmap.md)

## Repo Boundary

Custom / owned in the repo today:

- FastAPI service and API schemas
- Typer CLI
- settings/config precedence
- DB schema and Alembic migrations
- `pgvector` lifecycle and vector contract checks
- `SourceFile` / `Document` / `Chunk` / `Embedding` entities
- normalization, chunking, embedding, and persistence pipeline
- vector retrieval response schema and citation/provenance model
- Docker/runtime contract
- tests

Planned expansion still owned by this repo if implemented here:

- raw file storage boundary
- background embedding and annotation jobs
- entity, alias, document-entity, and optional chunk-entity persistence
- review provenance and task lifecycle
- lexical and entity index lifecycle
- hybrid retrieval fusion logic

Borrowed from LlamaIndex where it is the better fit:

- file readers
- document parsers
- node parsers/chunkers
- metadata extraction
- optional reranking
- optional eval utilities

## Runtime Shape

Implemented runtime shape today:

- native Python against a reachable Postgres instance
- local Docker Compose for repeatable development and integration testing

Current constraints:

- ingestion is synchronous in the CLI process
- retrieval is vector-only
- service startup does not create databases, install extensions, or run migrations
- there is no user upload surface or review UI in this repo

Runtime surfaces such as `context-service serve` and `uvicorn context_service.api.main:app` are verification-only. Database lifecycle work stays behind explicit DB commands.

## Common Commands

Initialize the database resources:

```bash
context-service db init
```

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

Serve the retrieval API:

```bash
context-service serve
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
