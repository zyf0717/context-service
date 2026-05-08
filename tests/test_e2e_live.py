from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from tests.artifacts import artifact_dir
from tests.artifacts import write_json_artifact
from tests.artifacts import write_text_artifact


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def _wait_for_healthcheck(base_url: str, timeout_seconds: float = 10.0) -> httpx.Response:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None

    with httpx.Client(timeout=0.5) as client:
        while time.monotonic() < deadline:
            try:
                response = client.get(f"{base_url}/api/health")
                if response.status_code == 200:
                    return response
            except httpx.HTTPError as exc:
                last_error = exc
            time.sleep(0.1)

    raise AssertionError(f"Timed out waiting for live healthcheck: {last_error!r}")


def _wait_for_log_content(log_path: Path, expected_text: str, timeout_seconds: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_seconds

    while time.monotonic() < deadline:
        if log_path.exists() and expected_text in log_path.read_text():
            return
        time.sleep(0.1)

    raise AssertionError(f"Timed out waiting for log content in {log_path}")


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def test_live_server_healthcheck_and_logging() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    port = _get_free_port()
    artifact_directory = artifact_dir("e2e_live", "live_server_healthcheck_and_logging")
    log_directory = artifact_directory / "logs"
    stdout_path = artifact_directory / "server.stdout.log"
    stderr_path = artifact_directory / "server.stderr.log"
    response_path = artifact_directory / "health-response.json"
    summary_path = artifact_directory / "run-summary.json"
    env = os.environ.copy()
    env.update(
        {
            "CONTEXT_SERVICE_ENVIRONMENT": "test",
            "CONTEXT_SERVICE_DATABASE_CHECK_ON_STARTUP": "false",
            "CONTEXT_SERVICE_HOST": "127.0.0.1",
            "CONTEXT_SERVICE_PORT": str(port),
            "CONTEXT_SERVICE_LOG_DIRECTORY": str(log_directory),
            "CONTEXT_SERVICE_LOG_FILENAME": "e2e.log",
        }
    )

    with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr_file:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "context_service.cli.main",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=str(repo_root),
            env=env,
            stdout=stdout_file,
            stderr=stderr_file,
        )

        try:
            response = _wait_for_healthcheck(f"http://127.0.0.1:{port}")
            response_json = response.json()
            assert response_json["status"] == "ok"
            response_path.write_text(json.dumps(response_json, indent=2, sort_keys=True), encoding="utf-8")

            log_path = log_directory / "e2e.log"
            _wait_for_log_content(log_path, "Starting context service")
        finally:
            process.terminate()
            process.wait(timeout=10)

    summary = {
        "artifact_directory": str(artifact_directory),
        "http_response_path": str(response_path),
        "log_path": str(log_directory / "e2e.log"),
        "stderr_path": str(stderr_path),
        "stdout_path": str(stdout_path),
        "health_response": json.loads(_read_text(response_path)),
        "log_excerpt": _read_text(log_directory / "e2e.log"),
        "stderr_excerpt": _read_text(stderr_path),
        "stdout_excerpt": _read_text(stdout_path),
    }
    write_json_artifact("e2e_live", "live_server_healthcheck_and_logging", payload=summary)
    write_text_artifact("e2e_live", "live_server_healthcheck_and_logging", content=summary["log_excerpt"])
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    assert summary["health_response"]["status"] == "ok"
    assert "Starting context service" in summary["log_excerpt"]
    assert "Launching uvicorn" in summary["stderr_excerpt"]
