from pathlib import Path

from context_service.config.settings import Settings
from context_service.logging import configure_logging
from context_service.logging import resolve_log_path


def test_configure_logging_creates_log_directory(tmp_path: Path) -> None:
    settings = Settings(
        log_directory=tmp_path / "runtime-logs",
        log_filename="service.log",
    )

    log_path = configure_logging(settings)

    assert log_path == resolve_log_path(settings)
    assert log_path.parent.exists()
