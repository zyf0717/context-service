# Architecture

## Repo Boundary

This repo owns the service/runtime contract and the persisted retrieval model.

Custom / owned in this repo:

- FastAPI service
- Typer CLI
- settings/config precedence
- DB schema
- Alembic migrations
- pgvector lifecycle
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

## Runtime Flow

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
    T --> U[Normalize text and compute SHA-256 hash]
    U --> V[chunk_document_content]
    V --> W{Embedding backend}
    W --> X[hashing-v1 deterministic baseline]
    W --> Y[sentence-transformer BAAI/bge-small-en-v1.5]
    X --> ZA[Validate backend, model, dimension]
    Y --> ZA
    ZA --> Z[Persist source, document, chunk, embedding rows]
    Z --> M

    AA[POST /api/retrieve or query-similar] --> F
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
