from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings
from pydantic_settings import PydanticBaseSettingsSource
from pydantic_settings import SettingsConfigDict
from pydantic_settings import YamlConfigSettingsSource

from context_service.pipeline.chunking import DEFAULT_CHUNK_OVERLAP_TOKENS
from context_service.pipeline.chunking import DEFAULT_CHUNK_SIZE_TOKENS
from context_service.pipeline.embedding import BGE_SMALL_EN_V1_5_DIMENSIONS
from context_service.pipeline.embedding import BGE_SMALL_EN_V1_5_MODEL
from context_service.pipeline.embedding import BGE_SMALL_EN_V1_5_QUERY_PREFIX


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config.yaml"


def get_config_path() -> Path:
    configured_path = os.environ.get("CONTEXT_SERVICE_CONFIG_PATH")
    if configured_path:
        return Path(configured_path).expanduser()
    return DEFAULT_CONFIG_PATH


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
    chunking_backend: Literal["native", "llamaindex_sentence"] = "llamaindex_sentence"
    chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS
    embedding_backend: Literal["hashing", "remote_http", "onnx", "sentence_transformer"] = "onnx"
    embedding_model_name: str = BGE_SMALL_EN_V1_5_MODEL
    embedding_dimensions: int = BGE_SMALL_EN_V1_5_DIMENSIONS
    embedding_query_prefix: str = BGE_SMALL_EN_V1_5_QUERY_PREFIX
    embedding_device: str = "cpu"
    embedding_device_policy: Literal["require", "auto", "forbid"] = "forbid"
    embedding_cache_directory: str | None = None
    embedding_remote_url: str | None = None
    embedding_remote_timeout_seconds: float = 30.0
    embedding_remote_bearer_token: str | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="CONTEXT_SERVICE_",
        case_sensitive=False,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_settings = YamlConfigSettingsSource(settings_cls, yaml_file=get_config_path())
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            yaml_settings,
            file_secret_settings,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
