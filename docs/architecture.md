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
- `SourceFile` / `Document` / `Chunk` / `Embedding` / `Entity` entities
- manifest ingestion and derived search-index lifecycle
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
    W --> X[hashing-v1 test-only deterministic baseline]
    W --> Y[onnx BAAI/bge-small-en-v1.5]
    X --> ZA[Validate backend, model, dimension]
    Y --> ZA
    ZA --> Z[Persist source, document, chunk, embedding rows]
    Z --> M

    AB[context-service ingest-entity-manifest PATH] --> F
    F --> AC[Parse YAML and normalize keys or aliases]
    AC --> AD[Upsert entities and aliases]
    AD --> AE[Resolve source_uri and upsert document_entities]
    AE --> M

    AF[context-service rebuild-search-index] --> F
    F --> AG[Build derived search text from chunks plus linked entities]
    AG --> AH[Persist chunk_search_index rows]
    AH --> M

    AI[POST /api/retrieve or query-similar] --> F
    F --> AJ[Normalize and validate retrieval request]
    AJ --> AK[Resolve exact alias matches when mode requires]
    AK --> AL[Build document-level entity enrichment context]
    AL --> AM{Mode-aware candidate retrieval}
    AM --> AN[Vector candidates]
    AM --> AO[Lexical candidates]
    AM --> AP[Entity-linked candidates for hybrid]
    M --> AN
    M --> AO
    M --> AP
    AN --> AQ[Shared ranking or passthrough stage]
    AO --> AQ
    AP --> AQ
    AQ --> AT[Shape RetrievedChunk results with diagnostics]
    AT --> AU[JSON response]

    AR[pytest unit, live, and e2e suites] --> G
    AR --> S
    AR --> AB
    AR --> AF
    AR --> AI
```

## Retrieval Pipeline

The retrieval package now uses one staged pipeline for all three modes.

```text
request normalization and validation
→ query entity resolution when mode != semantic
→ document-level entity enrichment context
→ mode-aware candidate retrieval
→ shared ranking or passthrough stage
→ RetrievedChunk response shaping
```

Notes:

- semantic mode uses the shared pipeline but only executes the vector candidate path
- lexical mode uses the shared pipeline with lexical candidates plus document-level entity enrichment
- hybrid mode combines vector, lexical, and entity-linked candidates through the shared fusion stage
- document-level matched entity keys are propagated during final result shaping

## Components

```text
context-service/
  src/
    context_service/
      api/              # Search and retrieval endpoints
      cli/              # Ingestion and maintenance commands
      connectors/       # Local-file and manifest ingestion adapters
      pipeline/         # Parsing, chunking, embedding, and search-text builders
      retrieval/        # Shared staged retrieval pipeline, candidate producers, entity enrichment, and fusion logic
      db/               # SQLAlchemy models and database access
      schemas/          # Pydantic request and response models
      config/           # Runtime settings
      workers/          # Background ingestion jobs
      examples/         # Test documents only, not project manifests
  alembic/              # Database migration scripts
  tests/                # Unit and integration tests
  alembic.ini           # Alembic configuration
  Dockerfile            # Container definition
  docker-compose.yml    # Local containerized runtime
  config.yaml           # Non-sensitive runtime defaults
  pyproject.toml        # Python project metadata and dependencies
  .env.example          # Example environment variables
```
