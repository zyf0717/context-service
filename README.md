# context-service

A reusable Python-based context service is provided for project-scoped retrieval, citation, and RAG workflows.

Each instance is intended to serve one project or knowledge domain. Documents and structured records are ingested from supported sources, normalized into a common format, chunked, embedded, and indexed in a project-scoped Postgres database with pgvector. Context, metadata, source links, document state, and retrieval logs are kept separate across instances.

The repository is designed as an infrastructure module rather than a single chatbot application. It can be run natively as a Python service during development, or deployed as a containerized service for production and repeatable project-level use.

## Entry Points

The primary entrypoint is the `context-service` CLI defined in `pyproject.toml`.

Current commands include:

- `context-service serve` to run the FastAPI app with Uvicorn
- `context-service db init` to create the target database if needed, run migrations, and verify `pgvector`
- `context-service db upgrade` to apply Alembic migrations to the configured database
- `context-service db ping` to verify connectivity and report database/extension status
- `context-service ingest-local-file <path>` to ingest one local `.txt` or `.md` file through the current native pipeline
- `context-service show-config` to print resolved runtime settings

Container entrypoints are:

- `Dockerfile`: runs `context-service serve --host 0.0.0.0 --port 8100`
- `docker-compose.yml`: runs the API container plus an optional Postgres container based on `pgvector/pgvector:pg16`

## Core Features

- Project-specific context is isolated per instance.
- Source ingestion is handled through modular connectors.
- Documents are normalized, hashed, and versioned.
- Text is chunked and embedded for semantic retrieval.
- Metadata and access scopes are stored alongside vectors.
- Hybrid search can be supported through Postgres full-text search and pgvector.
- Retrieved context is returned with citations and source metadata.
- Downstream applications can consume retrieval results through an API.
- Native Python and containerized workflows are both supported.

## Intended Use

This service is intended to provide a governed context layer for project-specific knowledge workflows, including internal search, document retrieval, expert-finding tools, WordPress integrations, research dashboards, and LLM-assisted search interfaces.

Instead of pooling all organizational knowledge into one shared vector database, each project can be given its own isolated context service. Retrieval results are kept cleaner, accidental leakage is reduced, and ingestion rules can be customized per project.

## Runtime Model

The service can be run in two modes:

### Native Python

A native Python workflow is intended for development, testing, local ingestion, and debugging.

Typical components include:

- a Python virtual environment
- a FastAPI application
- ingestion scripts or CLI commands
- Alembic database migrations
- local environment variables
- a local or remote Postgres database with pgvector

Default native API binding:

- host `0.0.0.0`
- port `8100`

Minimal native workflow from a reachable Postgres server:

1. set `CONTEXT_SERVICE_DATABASE_URL`
2. optionally set `CONTEXT_SERVICE_DATABASE_ADMIN_URL`
3. run `context-service db init`
4. use `context-service db ping` or `context-service db upgrade` as needed
5. run `context-service serve`

Typical native development split:

1. run Postgres however you prefer
2. point `CONTEXT_SERVICE_DATABASE_URL` at that database
3. run `context-service db init`
4. run `context-service serve --host 0.0.0.0 --port 8100`

### Containerized Deployment

A containerized workflow is intended for reproducible project deployment.

A typical deployment includes:

- an API container
- an ingestion worker or scheduled ingestion process
- a Postgres database with pgvector
- project-specific environment variables
- project-specific source connectors
- mounted volumes or object storage for source files, if required

Minimal repo-owned container bootstrap:

1. run `docker compose up -d db`
2. wait for the `db` service to become healthy
3. if running the CLI natively against the Compose database, set `CONTEXT_SERVICE_DATABASE_URL=postgresql+psycopg://context_service:context_service@localhost:8101/context_service`
4. run `context-service db init`
5. run `docker compose up api` when you want the API container as well

Current Compose bindings:

- API host port `8100` -> container port `8100`
- Postgres host port `8101` -> container port `5432`
- Postgres Docker volume `context_service_postgres_data`

Useful runtime combinations:

1. native API + external/native Postgres
2. native API + Compose Postgres via `docker compose up -d db`
3. Compose API + Compose Postgres via `docker compose up`

Multiple instances can be deployed side by side, with each instance maintaining its own context store.

## Components

The repository may include:

```text
context-service/
  src/
    context_service/
      api/              # Search and retrieval endpoints
      cli/              # Ingestion and maintenance commands
      connectors/       # Source-specific ingestion adapters
      pipeline/         # Parsing, chunking, embedding, and indexing
      retrieval/        # Vector, keyword, and hybrid retrieval logic
      db/               # SQLAlchemy models and database access
      schemas/          # Pydantic request and response models
      config/           # Runtime settings
      workers/          # Background ingestion jobs
      examples/         # Test documents
      scripts/          # Ad-hoc scripts for development and testing
  alembic/            # Database migration scripts
  tests/              # Unit and integration tests
  alembic.ini         # Alembic configuration
  Dockerfile          # Container definition
  docker-compose.yml  # Local containerized runtime
  pyproject.toml      # Python project metadata and dependencies
  .env.example        # Example environment variables
```

## Roadmap

Initial success condition: given one (or a few) local text or Markdown file, the service can ingest it, chunk it, embed it, store it in pgvector, retrieve relevant chunks by query, return citations, and pass an end-to-end test in both native Python and Docker Compose.

Track the minimum sequential work needed to satisfy that condition.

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
