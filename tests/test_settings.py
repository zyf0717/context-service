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