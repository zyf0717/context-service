from __future__ import annotations

import pytest

from context_service.retrieval import DEFAULT_RETRIEVAL_QUERY


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--bge-query",
        action="store",
        default=DEFAULT_RETRIEVAL_QUERY,
        help="Override the retrieval query used by the live BGE/Postgres end-to-end test.",
    )


def get_bge_live_query(config: pytest.Config) -> str:
    configured_query = str(config.getoption("--bge-query")).strip()
    return configured_query or DEFAULT_RETRIEVAL_QUERY
