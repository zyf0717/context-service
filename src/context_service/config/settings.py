from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings
from pydantic_settings import SettingsConfigDict


class Settings(BaseSettings):
    service_name: str = "context-service"
    version: str = "0.1.0"
    environment: Literal["development", "test", "staging", "production"] = "development"
    host: str = "0.0.0.0"
    port: int = 8100
    api_prefix: str = "/api"
    log_level: str = "INFO"
    log_directory: Path = Path("logs")
    log_filename: str = "context-service.log"
    database_connect_timeout: int = 5
    database_check_on_startup: bool = True
    database_admin_url: str | None = None
    database_auto_create_vector_extension: bool = True
    database_url: str = (
        "postgresql+psycopg://context_service:context_service@localhost:5432/context_service"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="CONTEXT_SERVICE_",
        case_sensitive=False,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
