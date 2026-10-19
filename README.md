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
- manifest-driven entity and alias ingestion into Postgres
- manifest-driven document-to-entity links
- derived lexical/entity search index rebuilds
- semantic, lexical, and hybrid retrieval over CLI and HTTP
- shared staged retrieval pipeline across semantic, lexical, and hybrid modes
- live-tested native Python and Compose verification paths
- independent ONNX embedding API on port `8102`, reusable without Postgres

Planned expansion:

- user upload surface beyond the local CLI
- raw file or object-store persistence boundary
- background embedding and indexing workers
- entity annotation and review workflows outside the current MVP
- richer operator/runtime contracts and deployment shapes

## Entity-Aware Workflow

Status legend:

- `Implemented`: code path exists in the repo today
- `Planned`: not implemented in the repo today

```text
ingest document
→ store normalized document and chunks
→ store embeddings
→ ingest external entity manifest
→ link documents to canonical entities
→ rebuild lexical/entity search index
→ query with semantic, lexical, or hybrid retrieval
```

## What This Repo Is Today

- FastAPI retrieval API for semantic, lexical, and hybrid search
- Typer operational CLI for DB lifecycle, local ingest, entity manifest ingest, index rebuild, and query verification
- Postgres + `pgvector` persistence contract
- Alembic-managed schema lifecycle
- source/document/chunk/embedding/entity persistence model
- citation/provenance-preserving retrieval surface
- native Python and local Compose developer runtime

Not in the repo today:

- HTTP upload endpoint
- raw blob or object-store file persistence
- dedicated worker command for asynchronous ingestion
- LLM annotation proposal flow
- review UI or annotation task workflow
- checked-in project manifests or project-specific entity data

## Quickstart

This quickstart exercises the implemented path: local ingest -> chunk -> embed -> manifest link -> lexical/entity index -> retrieval.

1. create the project environment from `environment.yml` or install the package into your preferred Python environment
2. install the package shape you need:
   - `pip install .` for the default CPU-first ONNX semantic runtime
   - `pip install '.[sentence-transformers]'` for the optional heavier local/GPU sentence-transformers path
3. set `CONTEXT_SERVICE_DATABASE_URL`
4. optionally set `CONTEXT_SERVICE_DATABASE_ADMIN_URL`
5. start the independent model process with `context-service serve-embeddings` in another terminal; retrieval defaults to `http://127.0.0.1:8102/embed`
6. run `context-service db init`
7. run `context-service ingest-local-file <path>`
8. run `context-service ingest-entity-manifest <external-manifest.yaml>`
9. run `context-service rebuild-search-index`
10. query through either `context-service query-similar` or `POST /api/retrieve`

Current ingestion supports:

- plain text: `.txt`, `.md`, `.markdown`
- document readers via LlamaIndex: `.pdf`, `.pptx`, `.docx`

`context-service ingest-local-file` accepts either a single file or a directory. Directory ingestion is recursive and ingests supported files in nested subfolders.

Entity manifests are runtime/operator inputs. This repo does not ship checked-in project manifests, aliases, or document/entity mappings.

Default runtime settings today:

- API host `0.0.0.0`
- API port `8100`
- default semantic backend `remote_http`
- independent model API on `127.0.0.1:8102`, using ONNX on CPU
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

## Implemented Entity Backend

Implemented backend commands:

- `context-service ingest-entity-manifest path/to/manifest.yaml`
- `context-service rebuild-search-index`
- `context-service rebuild-search-index --document-id <document_id>`
- `context-service query-similar --mode semantic|lexical|hybrid --debug`

Implemented manifest contract:

See the fully commented generic template at `docs/entity_manifest.template.yaml`.

```yaml
entities:
  - key: entity_one
    type: project
    display_name: Entity One
    aliases:
      - ENTITY_ONE
      - entity one

document_links:
  - source_uri: file:///absolute/path/to/doc.md
    entities:
      - key: entity_one
        relation_type: primary
        weight: 1.0
```

Matching rules in the current MVP:

- entity keys are normalized to canonical lowercase underscore form
- alias matching is exact on normalized alias text only
- canonical chunk content is never mutated with entity aliases
- lexical/entity recall is driven through the derived search index and document-entity links

## Planned Expansion

Near-term plans already reflected in `docs/roadmap.md` and `docs/entity_aware_ingestion_workflow.md`:

- split synchronous ingest into clearer service and worker boundaries
- define the raw-file storage contract explicitly, including object-store deployment modes
- add upload and operator-facing runtime contracts
- defer annotation/review workflows until the backend contract needs them

## Docs

- [Runtime](docs/runtime.md)
- [Retrieval API](docs/retrieval_api.md)
- [Database](docs/database.md)
- [Deployment](docs/deployment.md)
- [Architecture](docs/architecture.md)
- [Entity-Aware Ingestion Workflow](docs/entity_aware_ingestion_workflow.md)
- [Roadmap](docs/roadmap.md)

## Repo Boundary

Custom / owned in the repo today:

- FastAPI service and API schemas
- Typer CLI
- settings/config precedence
- DB schema and Alembic migrations
- `pgvector` lifecycle and vector contract checks
- `SourceFile` / `Document` / `Chunk` / `Embedding` / `Entity` entities
- normalization, chunking, embedding, manifest ingestion, and index rebuild pipeline
- semantic, lexical, and hybrid retrieval response schema and citation/provenance model
- Docker/runtime contract
- tests

Planned expansion still owned by this repo if implemented here:

- raw file storage boundary
- background embedding and indexing jobs
- upload surface and operator-facing ingest contract
- optional future annotation/review lifecycle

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
- search-index rebuild is explicit via CLI
- manifest ingest is operator-driven and external to the repo
- service startup does not create databases, install extensions, or run migrations
- there is no user upload surface or annotation/review UI in this repo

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

Ingest an external entity manifest:

```bash
context-service ingest-entity-manifest /path/to/entity-manifest.yaml
```

Rebuild the derived search index:

```bash
context-service rebuild-search-index
```

Query with the default retrieval prompt:

```bash
context-service query-similar
```

Query in hybrid mode with debug diagnostics:

```bash
context-service query-similar --query "entity one" --debug
```

Serve the retrieval API:

```bash
context-service serve
```

Query over HTTP:

```bash
curl -X POST http://localhost:8100/api/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "entity one"}'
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
