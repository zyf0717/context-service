# Context Service Overview

This sample Markdown document is intended for early ingestion and retrieval validation.

## Scope

The service stores project-specific documents, keeps source metadata with each record, and prepares the content for later chunking and retrieval.

## Notes

- Markdown headings should remain readable after normalization.
- Relative formatting details are less important than stable content hashing.
- This file is deliberately small enough for fast local tests.

## Getting Started with Context Service

### Installation and Setup

The context service requires Python 3.13+ and PostgreSQL 14+ with the pgvector extension. The recommended setup uses conda for environment management:

```bash
conda env create -f environment.yml
conda activate context-service
```

Database connection strings should be provided via the `CONTEXT_SERVICE_DATABASE_URL` environment variable. For local development, use the included Docker Compose setup:

```bash
docker compose up -d db
```

This launches PostgreSQL on `localhost:8101` with the pgvector extension pre-installed.

### First Ingestion

After database initialization, ingest your first document using the CLI:

```bash
context-service ingest-local-file path/to/your/document.md
```

Or ingest a directory recursively:

```bash
context-service ingest-local-file src/context_service/examples
```

The command outputs JSON with ingestion metrics:
- `chunk_count`: Number of chunks created
- `embedding_count`: Number of embeddings generated
- `content_hash`: SHA-256 hash of normalized content
- `document_id`: UUID for the persisted document

### Running Queries

Start the API server:

```bash
context-service serve --host 127.0.0.1 --port 8100
```

Query for relevant content via HTTP POST:

```bash
curl -X POST http://localhost:8100/api/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "stable content hashing", "limit": 5}'
```

The response includes ranked chunks with citation labels and similarity scores.

The CLI query command defaults to `stable content hashing` and can be overridden:

```bash
context-service query-similar
context-service query-similar --query "generic company overview" --limit 5
```

## Configuration Management

The service uses a layered configuration approach with clear precedence rules:

1. Constructor arguments (highest priority, mainly for testing)
2. Environment variables prefixed with `CONTEXT_SERVICE_`
3. Values from `.env` file
4. Values from `config.yaml`
5. Hard-coded defaults (lowest priority)

This design allows:
- Secrets to remain in environment variables (never committed)
- Non-sensitive defaults to be version-controlled in YAML
- Deployment-specific overrides without modifying config files

### Example Configuration Override

To use a remote semantic embedding service:

```bash
export CONTEXT_SERVICE_EMBEDDING_BACKEND="remote_http"
export CONTEXT_SERVICE_EMBEDDING_REMOTE_URL="https://embed.example.internal/v1/embeddings"
export CONTEXT_SERVICE_EMBEDDING_MODEL_NAME="BAAI/bge-small-en-v1.5"
export CONTEXT_SERVICE_EMBEDDING_DIMENSIONS=384
```

Or add to `config.yaml`:

```yaml
embedding_backend: remote_http
embedding_model_name: "BAAI/bge-small-en-v1.5"
embedding_dimensions: 384
embedding_remote_url: "https://embed.example.internal/v1/embeddings"
```

## Content Hashing and Deduplication

The service implements stable content hashing to avoid duplicate processing:

### Normalization Pipeline

1. **BOM Removal**: Strip Unicode byte order marks (U+FEFF)
2. **Line Ending Standardization**: Convert `\r\n` and `\r` to `\n`
3. **Unicode Normalization**: Apply NFC (canonical composition)
4. **Hash Computation**: SHA-256 of UTF-8 encoded normalized content

This ensures that:
- Files from Windows and Unix produce identical hashes
- Different Unicode representations of the same text are deduplicated
- Formatting changes (e.g., trailing whitespace) don't trigger re-processing

### Deduplication Strategy

When ingesting a file:
1. Compute `content_hash` from normalized content
2. Check if a document with this hash already exists for the source file
3. If found, skip chunk and embedding generation
4. If not found, proceed with full pipeline

This saves computation and storage when re-ingesting unchanged files.

## Chunking Strategy

Documents are split into retrievable chunks using the LlamaIndex sentence splitter by default.

### Parameters

- **Chunking backend**: `llamaindex_sentence`
- **Chunk size**: 256 tokens
- **Chunk overlap**: 50 tokens

### Rationale

This keeps chunking aligned with sentence boundaries and semantic embedding behavior while preserving:
- deterministic chunk ordering
- exact citation labels
- source-relative character offsets for provenance

### Citation Labels

Each chunk receives a human-readable label like `sample.md#chunk-3`. These labels:
- Identify the source document
- Indicate chunk position for sequential reading
- Enable precise source attribution in RAG responses

## Embedding Models

The service supports multiple embedding backends:

### Hashing Backend (Testing)

For development and testing, a deterministic hashing backend generates fixed 384-dimensional vectors from chunk content. This backend:
- Requires no model downloads
- Produces consistent results across platforms
- Enables fast test execution
- Does not capture semantic meaning

### Semantic Backends (Production)

Constrained deployments should use a semantic backend that preserves the BGE baseline without making the core service depend on PyTorch:

#### Remote HTTP Backend (Preferred)

- **Backend**: `remote_http`
- **Model baseline**: `BAAI/bge-small-en-v1.5`
- **Dimensions**: 384
- **Operational shape**: keep embedding generation in a separate service/process boundary

#### ONNX Backend (Local Lightweight)

- **Backend**: `onnx`
- **Default local semantic backend**: yes
- **Model baseline**: `BAAI/bge-small-en-v1.5`
- **Dimensions**: 384

#### Sentence-Transformers Backend (Optional Heavy)

- **Backend**: `sentence_transformer`
- **Package extra**: `pip install '.[sentence-transformers]'`
- **Model baseline**: `BAAI/bge-small-en-v1.5`
- **Dimensions**: 384
- **Query prefix**: "Represent this sentence for searching relevant passages:"
- **Typical use**: optional heavier local or GPU-oriented runtime

## Database Schema

The service uses four core tables:

### source_files

Tracks ingestion sources:
- `source_uri`: Unique identifier (e.g., `file:///path/to/doc.md`)
- `source_type`: Type of source ("local_file", future: "github", "confluence")
- `display_name`: Human-readable name
- Timestamps for creation and updates

### documents

Stores normalized content:
- `source_file_id`: Foreign key to source
- `content_hash`: SHA-256 hash for deduplication
- `normalized_content`: Full text after normalization
- `source_metadata`: JSON with original path, size, modification time

### chunks

Contains retrievable text segments:
- `document_id`: Foreign key to document
- `chunk_index`: Position in document (0-indexed)
- `content`: The chunk text
- `char_start`, `char_end`: Offsets in original document
- `citation_label`: Human-readable reference

### embeddings

Stores vector representations:
- `chunk_id`: Foreign key to chunk (unique constraint)
- `embedding_model`: Model identifier
- `dimensions`: Vector dimensionality
- `embedding_values`: pgvector column for cosine similarity search

## Performance Tuning

### Database Indexes

The schema includes indexes on:
- `source_files.source_uri` (unique)
- `documents.source_file_id`, `documents.content_hash`
- `chunks.document_id`, `chunks.chunk_index`
- `embeddings.chunk_id` (unique)
- `embeddings.embedding_values` (vector index for ANN search)

### Query Optimization

For large document sets:
- Use `LIMIT` to retrieve only top-k results
- Consider adding filters on `source_type` or `document.created_at`
- Monitor query latency via database slow query logs
- Adjust pgvector index parameters for speed/accuracy tradeoff

### Embedding Cache

Sentence-transformers models are cached in `tmp/models/` by default. This directory should:
- Be mounted as a volume in Docker deployments
- Have sufficient disk space (models range from 100 MB to 1 GB+)
- Be backed up separately from the database

## Troubleshooting

### Model Download Issues

If embedding model downloads hang:
- Check internet connectivity and proxy settings
- Verify sufficient disk space in cache directory
- Try manually downloading via `huggingface-cli`
- Check firewall rules for huggingface.co access

### Database Connection Failures

If the service can't connect to PostgreSQL:
- Verify `CONTEXT_SERVICE_DATABASE_URL` is set correctly
- Check that PostgreSQL is running and accepting connections
- Ensure pgvector extension is installed: `CREATE EXTENSION vector;`
- Review firewall rules for database port (default: 5432)

### Retrieval Returns No Results

If queries return empty result sets:
- Verify documents were ingested: check `documents` table row count
- Confirm embeddings were generated: check `embeddings` table row count
- Test with broader queries to rule out semantic mismatch
- Check embedding model consistency between ingestion and query time

## Best Practices

1. **Separate instances per project**: Avoid mixing unrelated documents in one database
2. **Version control config.yaml**: Track non-sensitive configuration changes
3. **Use environment variables for secrets**: Never commit database credentials
4. **Monitor database size**: Large document sets require periodic maintenance
5. **Test with representative queries**: Validate retrieval quality before production deployment
6. **Keep models updated**: Newer embedding models often improve retrieval quality
