from __future__ import annotations

import pytest

from tests.e2e_helpers import REPO_ROOT
from tests.e2e_helpers import bootstrap_database
from tests.e2e_helpers import database_is_available
from tests.e2e_helpers import dump_completed_process
from tests.e2e_helpers import get_free_port
from tests.e2e_helpers import make_host_settings
from tests.e2e_helpers import parse_json_output
from tests.e2e_helpers import post_json
from tests.e2e_helpers import reset_runtime_caches
from tests.e2e_helpers import run_command
from tests.e2e_helpers import run_python_module
from tests.e2e_helpers import truncate_context_tables
from tests.e2e_helpers import wait_for_http
from tests.e2e_helpers import write_json


def test_native_python_ingest_embed_store_query_cite() -> None:
    settings = make_host_settings("context_service_test_native", host_port=8101)
    if not database_is_available(settings):
        pytest.skip("Live Postgres test database on localhost:8101 is unavailable.")

    bootstrap_database(settings)
    truncate_context_tables(settings)
    reset_runtime_caches()

    artifact_dir = REPO_ROOT / "tmp" / "test_artifacts" / "e2e_native" / "ingest_embed_store_query_cite"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    server_stdout = artifact_dir / "server.stdout.log"
    server_stderr = artifact_dir / "server.stderr.log"
    ingest_output = artifact_dir / "ingest-output.json"
    retrieve_output = artifact_dir / "retrieve-response.json"
    summary_output = artifact_dir / "summary.json"

    port = get_free_port()
    env = {
        "CONTEXT_SERVICE_DATABASE_ADMIN_URL": settings.database_admin_url or "",
        "CONTEXT_SERVICE_DATABASE_CHECK_ON_STARTUP": "false",
        "CONTEXT_SERVICE_DATABASE_URL": settings.database_url,
        "CONTEXT_SERVICE_EMBEDDING_BACKEND": "hashing",
        "CONTEXT_SERVICE_EMBEDDING_DIMENSIONS": "384",
        "CONTEXT_SERVICE_EMBEDDING_MODEL_NAME": "hashing-v1",
        "CONTEXT_SERVICE_EMBEDDING_QUERY_PREFIX": "",
        "CONTEXT_SERVICE_ENVIRONMENT": "test",
        "CONTEXT_SERVICE_HOST": "127.0.0.1",
        "CONTEXT_SERVICE_LOG_DIRECTORY": str(artifact_dir / "logs"),
        "CONTEXT_SERVICE_LOG_FILENAME": "native-e2e.log",
        "CONTEXT_SERVICE_PORT": str(port),
    }

    # Ingest all example files
    examples_dir = REPO_ROOT / "src" / "context_service" / "examples"
    example_files = sorted(examples_dir.glob("*.md")) + sorted(examples_dir.glob("*.txt"))
    ingest_results = []

    for example_file in example_files:
        ingest = run_command(
            [
                "conda",
                "run",
                "-n",
                "context-service",
                "python",
                "-m",
                "context_service.cli.main",
                "ingest-local-file",
                str(example_file),
            ],
            cwd=REPO_ROOT,
            env_overrides=env,
        )
        assert ingest.returncode == 0, f"{example_file.name}: {ingest.stderr}"
        ingest_payload = parse_json_output(ingest.stdout)
        ingest_results.append({"file": example_file.name, "result": ingest_payload})

    write_json(ingest_output, {"files_ingested": len(ingest_results), "results": ingest_results})

    process = run_python_module(
        ["serve", "--host", "127.0.0.1", "--port", str(port)],
        cwd=REPO_ROOT,
        env_overrides=env,
        stdout_path=server_stdout,
        stderr_path=server_stderr,
    )

    try:
        wait_for_http(f"http://127.0.0.1:{port}/api/health")
        response = post_json(
            f"http://127.0.0.1:{port}/api/retrieve",
            {"query": "stable content hashing", "limit": 3},
        )
        assert response.status_code == 200, response.text
        retrieve_payload = response.json()
        write_json(retrieve_output, retrieve_payload)
    finally:
        process.terminate()
        process.wait(timeout=10)

    summary = {
        "database_url": "postgresql+psycopg://context_service:***@localhost:8101/context_service_test_native",
        "files_ingested": len(ingest_results),
        "ingest_results": ingest_results,
        "retrieve": retrieve_payload,
        "server_stderr": server_stderr.read_text(encoding="utf-8"),
        "server_stdout": server_stdout.read_text(encoding="utf-8"),
    }
    write_json(summary_output, summary)

    # Verify we ingested multiple files
    assert len(ingest_results) >= 3
    total_chunks = sum(r["result"]["chunk_count"] for r in ingest_results)
    total_embeddings = sum(r["result"]["embedding_count"] for r in ingest_results)
    assert total_chunks >= len(ingest_results)
    assert total_embeddings >= len(ingest_results)
    assert len(retrieve_payload["results"]) > 0
