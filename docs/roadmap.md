# Roadmap

Initial success condition: given one or a few local text or Markdown files, the service can ingest them, chunk them, embed them, store them in pgvector, retrieve relevant chunks by query, return citations, and pass end-to-end tests in both native Python and Docker Compose.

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
- [x] Add one end-to-end test for native Python: ingest -> embed -> store -> query -> cite
- [x] Add one end-to-end test for Docker Compose: ingest -> embed -> store -> query -> cite

## Runtime And Correctness Hardening

- [x] Make DB lifecycle stricter and separate it from app startup
- [x] Make config precedence more precise and document it more explicitly
- [x] Add embedding backend, model, and dimension validation for ingestion and retrieval

## Deployment And Operability Roadmap

- [ ] Add a dedicated documented API startup contract, for example `uvicorn context_service.api.main:app`
- [ ] Split ingestion into its own deployable entrypoint or worker command
- [ ] Define the ingest storage boundary explicitly, including local volume and S3/object-store deployment modes
- [ ] Expand `.env.example` into a fuller operator-facing runtime contract
- [ ] Treat Compose as local/dev only, and add a separate production deployment shape

## Live Verification Checklist

- [x] Verify live Postgres ingest -> retrieve against an isolated test database with `pytest tests/test_live_postgres_ingest_retrieve.py`
- [x] Verify live Postgres ingest -> retrieve against an isolated test database using the default ONNX/BGE runtime with `RUN_BGE_LIVE_DB_E2E=1 pytest tests/test_live_postgres_bge_e2e.py`
- [x] Verify native Python end-to-end ingest -> embed -> store -> query -> cite against an isolated test database with `pytest tests/test_e2e_native.py`
- [x] Verify Docker Compose end-to-end ingest -> embed -> store -> query -> cite against `db` + `migrate` + `api` with `RUN_DOCKER_COMPOSE_E2E=1 pytest tests/test_e2e_docker_compose.py`

Helper scripts:

- `bash scripts/run_docker_compose_e2e.sh`
- `bash scripts/run_live_bge_db_e2e.sh`
