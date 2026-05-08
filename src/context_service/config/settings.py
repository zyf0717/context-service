from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings
from pydantic_settings import SettingsConfigDict


class Settings(BaseSettings):
    service_name: str = "context-service"
    version: str = "0.1.0"
    environment: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    api_prefix: str = "/api"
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

