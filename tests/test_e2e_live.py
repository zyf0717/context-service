from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx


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


def test_live_server_healthcheck_and_logging(tmp_path: Path) -> None:
    port = _get_free_port()
    log_directory = tmp_path / "logs"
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

    process = subprocess.Popen(
        [sys.executable, "-m", "context_service.cli.main", "serve", "--host", "127.0.0.1", "--port", str(port)],
        cwd="/home/yifei/repos/context-service",
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        response = _wait_for_healthcheck(f"http://127.0.0.1:{port}")
        assert response.json()["status"] == "ok"

        log_path = log_directory / "e2e.log"
        _wait_for_log_content(log_path, "Starting context service")
    finally:
        process.terminate()
        process.wait(timeout=10)
