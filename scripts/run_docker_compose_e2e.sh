#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUN_DOCKER_COMPOSE_E2E=1 conda run -n context-service pytest tests/test_e2e_docker_compose.py "$@"
