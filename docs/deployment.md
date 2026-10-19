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
- model API `127.0.0.1:8102` -> container port `8102`; independent of Postgres
- one-shot `migrate` service runs `context-service db init` before `api`
- Postgres Docker volume `context_service_postgres_data`
- retrieval uses `remote_http` at `http://embeddings:8102/embed`
- the separate model container serves ONNX/CPU and caches weights in `embedding_models`

Minimal bootstrap:

1. run `docker compose up --build api`
2. Compose starts `db` and `embeddings`, waits for health and migration completion, then starts `api`
3. inspect `docker compose logs migrate` if bootstrap fails

Start only the reusable model endpoint, without a database or `.env` file:

```bash
docker compose up --build embeddings
```

The embedding port is published only on loopback. Native clients use
`http://127.0.0.1:8102/embed`; containers on this Compose network use
`http://embeddings:8102/embed`. Other Compose projects can reach it through
explicitly configured host networking or a shared Docker network. Run one model
process/worker per instance to share its loaded weights and CPU budget.

Image variants from the shared Dockerfile:

1. `docker build -t context-service:core .`
2. `docker build --build-arg CONTEXT_SERVICE_INSTALL_EXTRAS=sentence-transformers -t context-service:torch .`

## Hybrid Local Development

Native app plus Compose Postgres:

1. run `docker compose up -d db`
2. wait for `db` to become healthy
3. set `CONTEXT_SERVICE_DATABASE_URL=postgresql+psycopg://context_service:context_service@localhost:8101/context_service`
4. choose an embedding path:
   - `remote_http` plus `CONTEXT_SERVICE_EMBEDDING_REMOTE_URL` for constrained production-like testing
   - `onnx` as an explicit in-process alternative
   - `hashing` only for deterministic test/smoke-test flows, not the normal runtime path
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
