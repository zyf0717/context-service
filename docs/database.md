# Database

This repo treats database bootstrap and runtime verification as separate concerns.

## Lifecycle Boundary

Bootstrap path:

- ensure target database exists
- ensure `pgvector` extension exists
- run Alembic migrations
- verify schema, extension, and vector dimensions

Runtime path:

- verify PostgreSQL connectivity
- verify `pgvector` is present
- verify required tables exist
- verify the `embeddings.embedding_values` column matches the persisted vector contract

Runtime surfaces do not mutate database state.

## Commands

Use these commands for explicit lifecycle control:

- `context-service db init`
- `context-service db upgrade`
- `context-service db ping`

Behavior:

- `db init`: create database if needed, ensure `pgvector`, run migrations, verify runtime readiness
- `db upgrade`: ensure `pgvector`, run migrations, verify runtime readiness
- `db ping`: connectivity and extension status only

## Persisted Vector Contract

Current persisted vector contract:

- backend compatibility is validated before ingestion and retrieval
- the persisted vector column is `vector(384)`
- the semantic baseline model is `BAAI/bge-small-en-v1.5`
- constrained deployments are expected to reach that baseline via `remote_http` or `onnx`
- `hashing-v1` is allowed only for deterministic tests, but persisted dimensions still must match `384`

If runtime settings do not match the persisted contract, ingestion and retrieval fail fast.

## Required Schema Surface

Runtime verification currently requires:

- `alembic_version`
- `source_files`
- `documents`
- `chunks`
- `embeddings`

Core persisted entities:

- `SourceFile`
- `Document`
- `Chunk`
- `Embedding`

These entities, their relationships, and the citation/provenance model are owned by this repo.
