from __future__ import annotations

import json
import os
import shutil

import pytest

from context_service.retrieval import DEFAULT_RETRIEVAL_QUERY
from tests.e2e_helpers import REPO_ROOT
from tests.e2e_helpers import dump_completed_process
from tests.e2e_helpers import get_free_port
from tests.e2e_helpers import post_json
from tests.e2e_helpers import run_command
from tests.e2e_helpers import temporary_file
from tests.e2e_helpers import wait_for_http
from tests.e2e_helpers import write_json


@pytest.mark.skipif(
    shutil.which("docker") is None or os.environ.get("RUN_DOCKER_COMPOSE_E2E") != "1",
    reason="Set RUN_DOCKER_COMPOSE_E2E=1 and ensure Docker is available to run Compose E2E.",
)
def test_docker_compose_ingest_embed_store_query_cite() -> None:
    api_port = get_free_port()
    db_port = get_free_port()
    embedding_port = get_free_port()
    project_name = f"context-service-e2e-{api_port}"
    database_name = "context_service_test_compose"

    artifact_dir = REPO_ROOT / "tmp" / "test_artifacts" / "e2e_docker_compose" / "ingest_embed_store_query_cite"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    compose_path = artifact_dir / "docker-compose.e2e.yml"
    env_path = artifact_dir / ".env"
    response_path = artifact_dir / "retrieve-response.json"
    summary_path = artifact_dir / "summary.json"

    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    compose_text = compose_text.replace("context: .", f"context: {REPO_ROOT}")
    compose_text = compose_text.replace("path: .env", f"path: {env_path}")
    compose_text = compose_text.replace('"' + "8100:8100" + '"', '"' + f"{api_port}:8100" + '"')
    compose_text = compose_text.replace('"' + "8101:5432" + '"', '"' + f"{db_port}:5432" + '"')
    compose_text = compose_text.replace('"127.0.0.1:8102:8102"', f'"127.0.0.1:{embedding_port}:8102"')

    env_text = "\n".join(
        [
            "CONTEXT_SERVICE_ENVIRONMENT=test",
            "CONTEXT_SERVICE_HOST=0.0.0.0",
            "CONTEXT_SERVICE_PORT=8100",
            "CONTEXT_SERVICE_API_PREFIX=/api",
            "CONTEXT_SERVICE_LOG_LEVEL=INFO",
            "CONTEXT_SERVICE_LOG_DIRECTORY=logs",
            "CONTEXT_SERVICE_LOG_FILENAME=context-service.log",
            "CONTEXT_SERVICE_DATABASE_CONNECT_TIMEOUT=5",
            "CONTEXT_SERVICE_DATABASE_CHECK_ON_STARTUP=true",
            "CONTEXT_SERVICE_DATABASE_ADMIN_URL=postgresql+psycopg://context_service:context_service@db:5432/postgres",
            "CONTEXT_SERVICE_DATABASE_AUTO_CREATE_VECTOR_EXTENSION=true",
            f"CONTEXT_SERVICE_DATABASE_URL=postgresql+psycopg://context_service:context_service@db:5432/{database_name}",
            "",
        ]
    )

    compose_cmd = ["docker", "compose", "-f", str(compose_path), "-p", project_name]
    down = None
    ingest = None
    ingest_payload: dict[str, object] | None = None
    response_payload: dict[str, object] | None = None

    with temporary_file(compose_path, compose_text), temporary_file(env_path, env_text):
        up_api = run_command([*compose_cmd, "up", "-d", "api"], cwd=REPO_ROOT)
        logs = run_command([*compose_cmd, "logs", "--no-color"], cwd=REPO_ROOT)
        ps = run_command([*compose_cmd, "ps", "-a"], cwd=REPO_ROOT)

        try:
            assert up_api.returncode == 0, up_api.stderr
            model_info = post_json(
                f"http://127.0.0.1:{embedding_port}/embed",
                {"texts": ["Independent embedding client."]},
            )
            assert model_info.status_code == 200, model_info.text
            assert len(model_info.json()["embeddings"][0]) == 384
            wait_for_http(f"http://127.0.0.1:{api_port}/api/health", timeout_seconds=30.0)
            ingest = run_command(
                [
                    *compose_cmd,
                    "exec",
                    "-T",
                    "api",
                    "context-service",
                    "ingest-local-file",
                    "/app/src/context_service/examples",
                ],
                cwd=REPO_ROOT,
            )
            assert ingest.returncode == 0, ingest.stderr
            ingest_payload = json.loads(ingest.stdout[ingest.stdout.find("{") : ingest.stdout.rfind("}") + 1])

            response = post_json(
                f"http://127.0.0.1:{api_port}/api/retrieve",
                {"query": DEFAULT_RETRIEVAL_QUERY, "limit": 3},
            )
            assert response.status_code == 200, response.text
            response_payload = response.json()
            write_json(response_path, response_payload)

            logs = run_command([*compose_cmd, "logs", "--no-color"], cwd=REPO_ROOT)
            ps = run_command([*compose_cmd, "ps", "-a"], cwd=REPO_ROOT)
        finally:
            down = run_command([*compose_cmd, "down", "-v"], cwd=REPO_ROOT)

    summary = {
        "compose_ingest": dump_completed_process(ingest) if ingest is not None else None,
        "compose_ingest_payload": ingest_payload,
        "compose_ps": dump_completed_process(ps),
        "compose_up_api": dump_completed_process(up_api),
        "docker_logs": dump_completed_process(logs),
        "down": dump_completed_process(down) if down is not None else None,
        "retrieve": response_payload,
    }
    write_json(summary_path, summary)

    assert response_payload is not None
    assert ingest_payload is not None
    assert "migrate" in ps.stdout
    assert "embeddings" in ps.stdout
    assert ingest_payload["files_ingested"] >= 3
    assert len(response_payload["results"]) > 0
