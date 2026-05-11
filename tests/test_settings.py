from __future__ import annotations

from pathlib import Path

from context_service.config.settings import Settings


def write_config(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def test_settings_load_yaml_defaults(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    write_config(
        config_path,
        """
host: 127.0.0.1
port: 9001
embedding_backend: hashing
embedding_model_name: hashing-v1
embedding_dimensions: 256
embedding_query_prefix: ""
embedding_device_policy: auto
chunking_backend: native
chunk_size_tokens: 128
chunk_overlap_tokens: 16
""".strip()
        + "\n",
    )
    monkeypatch.setenv("CONTEXT_SERVICE_CONFIG_PATH", str(config_path))

    settings = Settings(_env_file=None)

    assert settings.host == "127.0.0.1"
    assert settings.port == 9001
    assert settings.embedding_backend == "hashing"
    assert settings.embedding_model_name == "hashing-v1"
    assert settings.embedding_dimensions == 256
    assert settings.embedding_query_prefix == ""
    assert settings.embedding_device_policy == "auto"
    assert settings.chunking_backend == "native"
    assert settings.chunk_size_tokens == 128
    assert settings.chunk_overlap_tokens == 16


def test_environment_overrides_yaml_settings(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    write_config(
        config_path,
        """
host: 127.0.0.1
port: 9001
log_level: WARNING
""".strip()
        + "\n",
    )
    monkeypatch.setenv("CONTEXT_SERVICE_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("CONTEXT_SERVICE_PORT", "9010")
    monkeypatch.setenv("CONTEXT_SERVICE_LOG_LEVEL", "DEBUG")

    settings = Settings(_env_file=None)

    assert settings.host == "127.0.0.1"
    assert settings.port == 9010
    assert settings.log_level == "DEBUG"


def test_dotenv_overrides_yaml_when_process_env_is_missing(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    env_path = tmp_path / ".env"
    write_config(
        config_path,
        """
host: 127.0.0.1
port: 9001
""".strip()
        + "\n",
    )
    write_config(
        env_path,
        """
CONTEXT_SERVICE_PORT=9015
""".strip()
        + "\n",
    )
    monkeypatch.setenv("CONTEXT_SERVICE_CONFIG_PATH", str(config_path))

    settings = Settings(_env_file=env_path)

    assert settings.host == "127.0.0.1"
    assert settings.port == 9015


def test_constructor_values_override_environment_and_yaml(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    write_config(
        config_path,
        """
host: 127.0.0.1
port: 9001
""".strip()
        + "\n",
    )
    monkeypatch.setenv("CONTEXT_SERVICE_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("CONTEXT_SERVICE_PORT", "9010")

    settings = Settings(port=9020, _env_file=None)

    assert settings.host == "127.0.0.1"
    assert settings.port == 9020


def test_settings_default_to_onnx_semantic_backend() -> None:
    settings = Settings(_env_file=None)

    assert settings.chunking_backend == "llamaindex_sentence"
    assert settings.chunk_size_tokens == 256
    assert settings.chunk_overlap_tokens == 50
    assert settings.embedding_backend == "onnx"
    assert settings.embedding_model_name == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_dimensions == 384
    assert settings.embedding_device_policy == "forbid"
    assert settings.embedding_remote_url is None
