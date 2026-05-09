# Deployment

This repo currently supports two practical deployment shapes:

- native Python service against a reachable Postgres instance
- local Docker Compose for development and repeatable integration testing

## Docker Compose

Local Compose assets:

- `docker-compose.yml`
- `Dockerfile`

Current Compose contract:

- API host port `8100` -> container port `8100`
- Postgres host port `8101` -> container port `5432`
- one-shot `migrate` service runs `context-service db init` before `api`
- Postgres Docker volume `context_service_postgres_data`
- Compose defaults to the deterministic `hashing` backend for local smoke/development use

Minimal bootstrap:

1. run `docker compose up --build api`
2. Compose starts `db`, waits for health, runs `migrate`, then starts `api`
3. inspect `docker compose logs migrate` if bootstrap fails

Image variants from the shared Dockerfile:

1. `docker build -t context-service:core .`
2. `docker build --build-arg CONTEXT_SERVICE_INSTALL_EXTRAS=onnx -t context-service:onnx .`
3. `docker build --build-arg CONTEXT_SERVICE_INSTALL_EXTRAS=sentence-transformers -t context-service:torch .`

## Hybrid Local Development

Native app plus Compose Postgres:

1. run `docker compose up -d db`
2. wait for `db` to become healthy
3. set `CONTEXT_SERVICE_DATABASE_URL=postgresql+psycopg://context_service:context_service@localhost:8101/context_service`
4. choose an embedding path:
   - `remote_http` plus `CONTEXT_SERVICE_EMBEDDING_REMOTE_URL` for constrained production-like testing
   - `onnx` after installing `.[onnx]` for local lightweight semantics
   - `hashing` for deterministic smoke tests only
5. run `context-service db init`
6. run `context-service serve --host 0.0.0.0 --port 8100`

## Native Service Against External Postgres

Minimal operator workflow:

1. provision Postgres with `pgvector`
2. set `CONTEXT_SERVICE_DATABASE_URL`
3. optionally set `CONTEXT_SERVICE_DATABASE_ADMIN_URL`
4. set `CONTEXT_SERVICE_EMBEDDING_BACKEND=remote_http` and `CONTEXT_SERVICE_EMBEDDING_REMOTE_URL=<embedding-service-url>` for constrained deployments
5. run `context-service db init`
6. run `context-service serve`

## Current Scope

Compose is local/dev oriented. This repo does not yet define a production-specific deployment shape beyond the service and database contracts above.
