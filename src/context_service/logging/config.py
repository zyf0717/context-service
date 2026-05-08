from __future__ import annotations

import logging
from logging.config import dictConfig
from pathlib import Path

from context_service.config.settings import Settings
from context_service.config.settings import get_settings

LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def resolve_log_path(settings: Settings | None = None) -> Path:
    active_settings = settings or get_settings()
    log_directory = active_settings.log_directory.expanduser()
    if not log_directory.is_absolute():
        project_root = Path(__file__).resolve().parents[3]
        log_directory = project_root / log_directory
    return log_directory / active_settings.log_filename


def configure_logging(settings: Settings | None = None) -> Path:
    active_settings = settings or get_settings()
    log_path = resolve_log_path(active_settings)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "standard": {
                    "format": LOG_FORMAT,
                    "datefmt": DATE_FORMAT,
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "standard",
                    "level": active_settings.log_level.upper(),
                },
                "file": {
                    "class": "logging.handlers.RotatingFileHandler",
                    "formatter": "standard",
                    "filename": str(log_path),
                    "level": active_settings.log_level.upper(),
                    "maxBytes": 10 * 1024 * 1024,
                    "backupCount": 5,
                },
            },
            "root": {
                "handlers": ["console", "file"],
                "level": active_settings.log_level.upper(),
            },
        }
    )
    return log_path


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
