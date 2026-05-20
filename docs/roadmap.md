# Roadmap

Initial success condition: given one or a few local text or Markdown files plus an external entity manifest, the service can ingest them, chunk them, embed them, store them in Postgres, rebuild a derived lexical/entity index, retrieve relevant chunks by semantic, lexical, or hybrid query, return citations, and pass end-to-end tests in both native Python and Docker Compose.

Status convention:

- `Implemented`: code path exists in the repo
- `Live verified`: exercised against a live Postgres test database or the full Compose stack

## Implementation Checklist

- [x] Scaffold repository structure, packaging, container files, and base FastAPI app
- [x] Wire logging, runtime config, application startup, and Postgres/pgvector connectivity
- [x] Define the minimum schema for source files, documents, chunks, and embeddings
- [x] Create the first Alembic migration for that schema
- [x] Add one ingestion path for a local `.txt` or `.md` file
- [x] Normalize document content, compute a stable content hash, and capture source metadata
- [x] Parse and chunk the document into retrieval units
- [x] Add one embedding backend and generate embeddings for each chunk
- [x] Store chunks, embeddings, and citation metadata in Postgres with pgvector
- [x] Implement vector similarity retrieval for a free-text query
- [x] Expose one retrieval endpoint that returns ranked chunks with citations
- [x] Add manifest-driven entity and alias ingestion
- [x] Add manifest-driven document/entity links
- [x] Add derived lexical/entity search indexing
- [x] Add retrieval modes for semantic, lexical, and hybrid search
- [x] Add one end-to-end test for native Python: ingest -> embed -> store -> query -> cite
- [x] Add one end-to-end test for Docker Compose: ingest -> embed -> store -> query -> cite

## Runtime And Correctness Hardening

- [x] Make DB lifecycle stricter and separate it from app startup
- [x] Make config precedence more precise and document it more explicitly
- [x] Add embedding backend, model, and dimension validation for ingestion and retrieval
- [x] Keep alias resolution exact-only in the MVP to prevent cross-entity bleed
- [x] Keep project-specific entity manifests and document links out of the repo

## Deployment And Operability Roadmap

- [ ] Add a dedicated documented API startup contract, for example `uvicorn context_service.api.main:app`
- [ ] Split ingestion into its own deployable entrypoint or worker command
- [ ] Define the ingest storage boundary explicitly, including local volume and S3/object-store deployment modes
- [ ] Expand `.env.example` into a fuller operator-facing runtime contract
- [ ] Treat Compose as local/dev only, and add a separate production deployment shape
- [ ] Add an explicit operator workflow for managing external manifests across environments

## Deferred Product Work

Explicitly not part of the current backend MVP:

- [ ] LLM annotation proposal
- [ ] annotation review task lifecycle
- [ ] review UI
- [ ] upload UI or upload API
- [ ] asynchronous manifest ingest or search-index rebuild workers
- [ ] fuzzy, regex, or prefix alias resolution

## Live Verification Checklist

- [x] Verify live Postgres ingest -> retrieve against an isolated test database with `pytest tests/test_live_postgres_ingest_retrieve.py`
- [x] Verify live Postgres ingest -> retrieve against an isolated test database using the default ONNX/BGE runtime with `RUN_BGE_LIVE_DB_E2E=1 pytest tests/test_live_postgres_bge_e2e.py`
- [x] Verify native Python end-to-end ingest -> embed -> store -> query -> cite against an isolated test database with `pytest tests/test_e2e_native.py`
- [x] Verify Docker Compose end-to-end ingest -> embed -> store -> query -> cite against `db` + `migrate` + `api` with `RUN_DOCKER_COMPOSE_E2E=1 pytest tests/test_e2e_docker_compose.py`

Helper scripts:

- `bash scripts/run_docker_compose_e2e.sh`
- `bash scripts/run_live_bge_db_e2e.sh`
