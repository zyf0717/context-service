# Architecture Notes

The context service is designed as a project-scoped retrieval layer rather than a shared organizational index.

## Design Principles

1. Keep each project's data isolated.
2. Normalize source content before downstream processing.
3. Preserve enough source metadata to support citations later.

## Operational Guidance

Use local sample documents during early development so the ingestion path can be verified before external connectors are added.

## Data Model Architecture

The service uses a four-layer data model to support flexible retrieval and citation:

### Source Files Layer

Each ingested file creates a `SourceFile` record with a unique `source_uri`. This allows the system to track where content originated, support re-ingestion on updates, and maintain audit trails. The source type field enables future expansion to GitHub repositories, Confluence pages, or other external systems.

### Documents Layer

Documents represent normalized content with stable content hashing. Multiple source files can reference the same document if their content is identical after normalization. This deduplication strategy reduces storage costs and avoids redundant embedding computation.

The `content_hash` field uses SHA-256 of the normalized UTF-8 content. Unicode normalization (NFC) and line ending standardization (LF) ensure that identical semantic content produces identical hashes regardless of platform-specific encoding variations.

### Chunks Layer

Documents are split into chunks using recursive character splitting with configurable separators. Each chunk maintains:
- Start and end character offsets relative to the original document
- A citation label for human-readable references (e.g., "architecture-notes.md#chunk-3")
- The full chunk text for retrieval and context assembly

Chunk boundaries respect paragraph and sentence structure when possible, avoiding splits mid-sentence. The overlap parameter allows adjacent chunks to share context, improving retrieval quality for queries that span chunk boundaries.

### Embeddings Layer

Each chunk is embedded using the configured embedding backend. The service supports deterministic hashing for tests only, a remote HTTP semantic path for constrained deployments, an ONNX path for lightweight local semantics, and the optional sentence-transformers path for heavy local BGE inference. Embeddings are stored as pgvector types, enabling efficient cosine similarity search.

The embedding model name and dimensions are persisted alongside each embedding vector. This allows multiple embedding strategies to coexist in the same database during A/B testing or model migration scenarios.

## Query Flow and Retrieval Strategy

### Embedding Generation

When a query arrives at the `/api/retrieve` endpoint, it is first processed through the same embedding pipeline used for document chunks. The query embedding uses the same model and configuration, ensuring semantic compatibility between query and document vectors.

For BGE models, queries receive a special instruction prefix ("Represent this sentence for searching relevant passages:") that optimizes the model's attention mechanism for retrieval tasks rather than semantic similarity.

### Vector Search

The embedded query is compared against all chunk embeddings using cosine similarity (implemented via pgvector's `<=>` operator). Results are ranked by distance, with smaller distances indicating higher semantic relevance.

The search can be limited to top-k results and filtered by source metadata, document age, or content type. The database index on the embedding vector column enables sub-linear search time even with millions of chunks.

### Context Assembly

Retrieved chunks include their full text, citation labels, and similarity scores. The client receives sufficient information to assemble a contextual prompt with proper source attribution.

For RAG workflows, the top-k chunks can be concatenated with clear delimiters and injected into an LLM prompt. The citation labels enable the model to reference specific sources in its response.

## Deployment Patterns

### Development Mode

For local development and testing, the service runs natively using the conda environment with a local PostgreSQL instance. Database migrations are managed via Alembic, and the `ingest-local-file` CLI command enables rapid iteration on ingestion pipelines.

Configuration defaults live in `config.yaml`, with sensitive values in environment variables or `.env` files. This separation allows the YAML file to be committed to version control while keeping database credentials private.

### Docker Compose Deployment

The `docker-compose.yml` defines a complete stack with the FastAPI service and PostgreSQL with pgvector. This setup is suitable for small-scale production deployments, integration testing, and CI/CD pipelines.

Volume mounts persist the database across container restarts, and health checks ensure the service doesn't accept traffic until migrations complete.

### Production Considerations

For production deployments, consider:
- **Managed PostgreSQL**: Use cloud provider databases (AWS RDS, Azure Database, etc.) with pgvector extension support
- **Connection pooling**: Configure SQLAlchemy pool size based on expected concurrent query load
- **API authentication**: Add FastAPI dependencies for JWT or API key validation
- **Rate limiting**: Implement request throttling to prevent abuse
- **Monitoring**: Export metrics for embedding latency, query volume, and database performance
- **Backup strategy**: Regular snapshots of the PostgreSQL database, particularly before model migrations

## Extension Points

The architecture is designed for extensibility:

- **Connectors**: The `connectors/` module can be extended with GitHub, Confluence, or S3 adapters
- **Chunking strategies**: The `pipeline/chunking.py` module supports custom splitter implementations
- **Embedding backends**: The runtime embedding system can integrate the current BGE baseline through remote HTTP, ONNX, or sentence-transformers, and can be extended with additional external embedding services
- **Retrieval algorithms**: The vector search can be augmented with hybrid search (BM25 + vector), reranking, or ensemble methods

## Testing Strategy

The test suite covers multiple deployment scenarios:

- **Unit tests**: Validate individual functions like chunking, normalization, and hashing
- **Integration tests**: Exercise the full pipeline from ingestion to retrieval using in-memory or test databases
- **E2E tests**: Launch the full service stack and verify via HTTP API calls
- **BGE validation tests**: Specifically validate production embedding models with real semantic queries

Test artifacts are written to `tmp/test_artifacts/` with JSON output for debugging and regression analysis.
