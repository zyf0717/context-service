#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUN_BGE_LIVE_DB_E2E=1 conda run -n context-service pytest tests/test_live_postgres_bge_e2e.py "$@"
