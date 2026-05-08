# context-service

A reusable Python-based context service is provided for project-scoped retrieval, citation, and RAG workflows.

Each instance is intended to serve one project or knowledge domain. Documents and structured records are ingested from supported sources, normalized into a common format, chunked, embedded, and indexed in a project-scoped Postgres database with pgvector. Context, metadata, source links, document state, and retrieval logs are kept separate across instances.

The repository is designed as an infrastructure module rather than a single chatbot application. It can be run natively as a Python service during development, or deployed as a containerized service for production and repeatable project-level use.

## Configuration

Non-sensitive runtime defaults live in `config.yaml`.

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

In other words, `.env` can override values from the selected YAML file, but it does not select a different YAML file.

## Entry Points

The primary entrypoint is the `context-service` CLI defined in `pyproject.toml`.

Current commands include:

- `context-service serve` to run the FastAPI app with Uvicorn; startup performs verification-only checks and does not create databases, install extensions, or run migrations
- `context-service db init` to create the target database if needed, ensure `pgvector`, run migrations, and verify schema plus vector dimensions
- `context-service db upgrade` to ensure `pgvector`, apply Alembic migrations to the configured database, and verify schema plus vector dimensions
- `context-service db ping` to verify connectivity and report database/extension status
- `context-service ingest-local-file <path>` to ingest one local `.txt` or `.md` file through the current native pipeline
- `context-service show-config` to print resolved runtime settings

Container entrypoints are:

- `Dockerfile`: runs `context-service serve --host 0.0.0.0 --port 8100`
- `docker-compose.yml`: runs a one-shot `migrate` service plus the API container and a Postgres container based on `pgvector/pgvector:pg16`

## Core Features

- Project-specific context is isolated per instance.
- Source ingestion is handled through modular connectors.
- Documents are normalized, hashed, and versioned.
- Text is chunked and embedded for semantic retrieval.
- Metadata and access scopes are stored alongside vectors.
- Hybrid search can be supported through Postgres full-text search and pgvector.
- Retrieved context is returned with citations and source metadata.
- Downstream applications can consume retrieval results through an API.
- The default runtime embedding backend is `BAAI/bge-small-en-v1.5` with `vector(384)` persistence.
- `hashing-v1` remains available as a deterministic local/test scaffold and can be pinned explicitly for repeatable DB-backed tests.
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
- repo-owned `config.yaml` plus local environment overrides
- a local or remote Postgres database with pgvector

Default native API binding:

- host `0.0.0.0`
- port `8100`

Minimal native workflow from a reachable Postgres server:

1. review `config.yaml` and adjust non-sensitive defaults if needed
2. set `CONTEXT_SERVICE_DATABASE_URL`
3. optionally set `CONTEXT_SERVICE_DATABASE_ADMIN_URL`
4. optionally override YAML-backed settings via `CONTEXT_SERVICE_*`; defaults are `sentence_transformer`, `BAAI/bge-small-en-v1.5`, and `384` dimensions
5. run `context-service db init`
6. use `context-service db ping` or `context-service db upgrade` as needed
7. run `context-service serve`

`context-service serve` and `uvicorn context_service.api.main:app` are runtime surfaces, not bootstrap commands. They verify the configured database state on startup when `database_check_on_startup=true`, but they do not create databases or mutate schema state.

Typical native development split:

1. run Postgres however you prefer
2. point `CONTEXT_SERVICE_DATABASE_URL` at that database
3. choose runtime embeddings:
  BGE runtime: leave the default `sentence_transformer` settings in `config.yaml`
   deterministic test scaffold: set `CONTEXT_SERVICE_EMBEDDING_BACKEND=hashing`, `CONTEXT_SERVICE_EMBEDDING_MODEL_NAME=hashing-v1`, and `CONTEXT_SERVICE_EMBEDDING_DIMENSIONS=384`
4. run `context-service db init`
5. run `context-service serve --host 0.0.0.0 --port 8100`

### BGE Validation

The lowest-friction repo-native path for validating `BAAI/bge-small-en-v1.5` is:

1. start the Compose Postgres dependency with `docker compose up -d db`
2. keep the default BGE settings from `config.yaml`
3. point `CONTEXT_SERVICE_DATABASE_URL` and optionally `CONTEXT_SERVICE_DATABASE_ADMIN_URL` at `localhost:8101`
4. run `bash scripts/run_live_bge_db_e2e.sh`

That script executes `RUN_BGE_LIVE_DB_E2E=1 conda run -n context-service pytest tests/test_live_postgres_bge_e2e.py`.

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

1. run `docker compose up --build api`
2. Compose starts `db`, waits for health, runs the one-shot `migrate` service, then starts `api`
3. the default container runtime uses `BAAI/bge-small-en-v1.5` and persists `vector(384)` embeddings
4. inspect `docker compose logs migrate` if schema bootstrap fails

Hybrid dev path with native Python and Compose Postgres:

1. run `docker compose up -d db`
2. wait for the `db` service to become healthy
3. set `CONTEXT_SERVICE_DATABASE_URL=postgresql+psycopg://context_service:context_service@localhost:8101/context_service`
4. for deterministic DB-backed tests, set `CONTEXT_SERVICE_EMBEDDING_BACKEND=hashing`, `CONTEXT_SERVICE_EMBEDDING_MODEL_NAME=hashing-v1`, and `CONTEXT_SERVICE_EMBEDDING_DIMENSIONS=384`
5. run `context-service db init`
6. run `context-service serve --host 0.0.0.0 --port 8100`

Current Compose bindings:

- API host port `8100` -> container port `8100`
- Postgres host port `8101` -> container port `5432`
- One-shot migration service `migrate` runs `context-service db init` before `api`
- Postgres Docker volume `context_service_postgres_data`

Useful runtime combinations:

1. native API + external/native Postgres
2. native API + Compose Postgres via `docker compose up -d db`
3. Compose API + Compose Postgres via `docker compose up api`

Multiple instances can be deployed side by side, with each instance maintaining its own context store.

## Repo Flow

```mermaid
flowchart TD
    A[Operator or developer] --> B{Choose runtime shape}
    B --> C[Native Python]
    B --> D[Local dev Compose]

    C --> F[Resolve settings]
    D --> F

    F --> G{Database lifecycle}
    G --> H[Ensure database exists]
    H --> I[Ensure pgvector extension]
    I --> J[Run Alembic migrations]
    J --> K[Verify schema, extension, and vector dimensions]
    K --> M[(Postgres plus pgvector)]

    F --> N{Start service surface}
    N --> O[context-service serve]
    N --> P[uvicorn context_service.api.main:app]
    O --> Q[FastAPI lifespan startup]
    P --> Q
    Q --> R[Startup health checks]
    R --> M

    S[context-service ingest-local-file PATH] --> F
    F --> T[prepare_local_document]
    T --> U[Normalize text plus compute SHA-256 content hash]
    U --> V[chunk_document_content]
    V --> W{Embedding backend}
    W --> X[hashing-v1 deterministic baseline]
    W --> Y[sentence-transformer BAAI/bge-small-en-v1.5]
    X --> ZA[Validate backend, model, dimension]
    Y --> ZA
    ZA --> Z[Persist source, document, chunk, embedding rows]
    Z --> M

    AA[POST /api/retrieve<br/>or query-similar] --> F
    F --> AB[Embed query with active backend]
    AB --> AC[Filter compatible embeddings]
    M --> AC
    AC --> AD[pgvector cosine_distance ranking]
    AD --> AE[RetrievedChunk results]
    AE --> AF[JSON response]

    AG[pytest unit, live, and e2e suites] --> G
    AG --> S
    AG --> AA
```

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
  config.yaml         # Non-sensitive runtime defaults
  pyproject.toml      # Python project metadata and dependencies
  .env.example        # Example environment variables
```

## Roadmap

Initial success condition: given one (or a few) local text or Markdown file, the service can ingest it, chunk it, embed it, store it in pgvector, retrieve relevant chunks by query, return citations, and pass an end-to-end test in both native Python and Docker Compose.

Track the minimum sequential work needed to satisfy that condition.

Status convention:

- `Implemented`: code path exists in the repo.
- `Live verified`: exercised against a live Postgres test database or the full Compose stack.

### Implementation Checklist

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

### Runtime And Correctness Hardening

- [x] Make DB lifecycle stricter and separate it from app startup
- [x] Make config precedence more precise and document it more explicitly
- [x] Add embedding backend, model, and dimension validation for ingestion and retrieval

### Deployment And Operability Roadmap

- [ ] Add a dedicated documented API startup contract, for example `uvicorn context_service.api.main:app`
- [ ] Split ingestion into its own deployable entrypoint or worker command
- [ ] Define the ingest storage boundary explicitly, including local volume and S3/object-store deployment modes
- [ ] Expand `.env.example` into a fuller operator-facing runtime contract
- [ ] Treat Compose as local/dev only, and add a separate production deployment shape

### Live Verification Checklist

- [x] Verify live Postgres ingest -> retrieve against an isolated test database with `pytest tests/test_live_postgres_ingest_retrieve.py`
- [x] Verify live Postgres ingest -> retrieve against an isolated test database using the BGE runtime with `RUN_BGE_LIVE_DB_E2E=1 pytest tests/test_live_postgres_bge_e2e.py`
- [x] Verify native Python end-to-end ingest -> embed -> store -> query -> cite against an isolated test database with `pytest tests/test_e2e_native.py`
- [x] Verify Docker Compose end-to-end ingest -> embed -> store -> query -> cite against `db` + `migrate` + `api` with `RUN_DOCKER_COMPOSE_E2E=1 pytest tests/test_e2e_docker_compose.py`

Helper script:

- `bash scripts/run_docker_compose_e2e.sh`
- `bash scripts/run_live_bge_db_e2e.sh`
