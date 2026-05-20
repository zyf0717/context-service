from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import httpx
from sqlalchemy import create_engine
from sqlalchemy import text

from context_service.config.settings import Settings
from context_service.config.settings import get_settings
from context_service.db.bootstrap import initialize_database_resources
from context_service.db.session import get_engine
from context_service.db.session import get_session_factory
from context_service.pipeline import DEFAULT_PERSISTED_EMBEDDING_DIMENSIONS
from context_service.pipeline import get_hashing_backend_settings


REPO_ROOT = Path(__file__).resolve().parents[1]


def make_host_settings(database_name: str, *, host_port: int) -> Settings:
    hashing_settings = get_hashing_backend_settings(dimensions=DEFAULT_PERSISTED_EMBEDDING_DIMENSIONS)
    return Settings(
        database_admin_url=f"postgresql+psycopg://context_service:context_service@localhost:{host_port}/postgres",
        database_check_on_startup=False,
        database_url=f"postgresql+psycopg://context_service:context_service@localhost:{host_port}/{database_name}",
        environment="test",
        **hashing_settings,
    )


def bootstrap_database(settings: Settings) -> dict[str, object]:
    return initialize_database_resources(settings)


def database_is_available(settings: Settings) -> bool:
    admin_url = settings.database_admin_url or settings.database_url
    engine = create_engine(admin_url, future=True, pool_pre_ping=True, connect_args={"connect_timeout": 2})
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
            return True
    except Exception:
        return False
    finally:
        engine.dispose()


def truncate_context_tables(settings: Settings) -> None:
    engine = create_engine(settings.database_url, future=True, pool_pre_ping=True)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    TRUNCATE TABLE chunk_search_index, document_entities, entity_aliases, entities, embeddings, chunks, documents, source_files
                    RESTART IDENTITY CASCADE
                    """
                )
            )
    finally:
        engine.dispose()


def reset_runtime_caches() -> None:
    if get_engine.cache_info().currsize:
        get_engine().dispose()
    get_engine.cache_clear()
    get_session_factory.cache_clear()
    get_settings.cache_clear()


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def wait_for_http(url: str, *, timeout_seconds: float = 20.0) -> httpx.Response:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None

    with httpx.Client(timeout=0.5) as client:
        while time.monotonic() < deadline:
            try:
                response = client.get(url)
                if response.status_code == 200:
                    return response
            except httpx.HTTPError as exc:
                last_error = exc
            time.sleep(0.1)

    raise AssertionError(f"Timed out waiting for HTTP endpoint {url}: {last_error!r}")


def post_json(url: str, payload: dict[str, object]) -> httpx.Response:
    with httpx.Client(timeout=10.0) as client:
        return client.post(url, json=payload)


def run_python_module(
    args: list[str],
    *,
    env_overrides: dict[str, str],
    cwd: Path | None = None,
    stdout_path: Path | None = None,
    stderr_path: Path | None = None,
) -> subprocess.Popen[str]:
    env = os.environ.copy()
    env.update(env_overrides)
    return subprocess.Popen(
        [sys.executable, "-m", "context_service.cli.main", *args],
        cwd=str(cwd or REPO_ROOT),
        env=env,
        stdout=stdout_path.open("w", encoding="utf-8") if stdout_path else subprocess.DEVNULL,
        stderr=stderr_path.open("w", encoding="utf-8") if stderr_path else subprocess.DEVNULL,
        text=True,
    )


def run_command(
    args: list[str],
    *,
    cwd: Path | None = None,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        args,
        cwd=str(cwd or REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


@contextmanager
def temporary_file(path: Path, content: str):
    previous = path.read_text(encoding="utf-8") if path.exists() else None
    path.write_text(content, encoding="utf-8")
    try:
        yield path
    finally:
        if previous is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(previous, encoding="utf-8")


def dump_completed_process(process: subprocess.CompletedProcess[str]) -> dict[str, object]:
    return {
        "args": process.args,
        "returncode": process.returncode,
        "stderr": process.stderr,
        "stdout": process.stdout,
    }


def parse_json_output(output: str) -> object:
    start = output.find("{")
    end = output.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Command output did not contain a JSON object: {output!r}")
    return json.loads(output[start : end + 1])


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
