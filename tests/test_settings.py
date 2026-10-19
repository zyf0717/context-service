from __future__ import annotations

from pathlib import Path

from context_service.config.settings import Settings



def write_config(path: Path, content: str) -> None:
    path.write_text(content, encoding='utf-8')



def test_settings_load_yaml_defaults(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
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
        + '\n',
    )
    monkeypatch.setenv('CONTEXT_SERVICE_CONFIG_PATH', str(config_path))

    settings = Settings(_env_file=None)

    assert settings.host == '127.0.0.1'
    assert settings.port == 9001
    assert settings.embedding_backend == 'hashing'
    assert settings.embedding_model_name == 'hashing-v1'
    assert settings.embedding_dimensions == 256
    assert settings.embedding_query_prefix == ''
    assert settings.embedding_device_policy == 'auto'
    assert settings.chunking_backend == 'native'
    assert settings.chunk_size_tokens == 128
    assert settings.chunk_overlap_tokens == 16



def test_environment_overrides_yaml_settings(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    write_config(
        config_path,
        """
host: 127.0.0.1
port: 9001
log_level: WARNING
""".strip()
        + '\n',
    )
    monkeypatch.setenv('CONTEXT_SERVICE_CONFIG_PATH', str(config_path))
    monkeypatch.setenv('CONTEXT_SERVICE_PORT', '9010')
    monkeypatch.setenv('CONTEXT_SERVICE_LOG_LEVEL', 'DEBUG')

    settings = Settings(_env_file=None)

    assert settings.host == '127.0.0.1'
    assert settings.port == 9010
    assert settings.log_level == 'DEBUG'



def test_dotenv_overrides_yaml_when_process_env_is_missing(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    env_path = tmp_path / '.env'
    write_config(
        config_path,
        """
host: 127.0.0.1
port: 9001
""".strip()
        + '\n',
    )
    write_config(
        env_path,
        """
CONTEXT_SERVICE_PORT=9015
""".strip()
        + '\n',
    )
    monkeypatch.setenv('CONTEXT_SERVICE_CONFIG_PATH', str(config_path))

    settings = Settings(_env_file=env_path)

    assert settings.host == '127.0.0.1'
    assert settings.port == 9015



def test_constructor_values_override_environment_and_yaml(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    write_config(
        config_path,
        """
host: 127.0.0.1
port: 9001
""".strip()
        + '\n',
    )
    monkeypatch.setenv('CONTEXT_SERVICE_CONFIG_PATH', str(config_path))
    monkeypatch.setenv('CONTEXT_SERVICE_PORT', '9010')

    settings = Settings(port=9020, _env_file=None)

    assert settings.host == '127.0.0.1'
    assert settings.port == 9020



def test_settings_default_to_standalone_embedding_service() -> None:
    settings = Settings(_env_file=None)

    assert settings.chunking_backend == 'llamaindex_sentence'
    assert settings.chunk_size_tokens == 256
    assert settings.chunk_overlap_tokens == 50
    assert settings.embedding_backend == 'remote_http'
    assert settings.embedding_model_name == 'BAAI/bge-small-en-v1.5'
    assert settings.embedding_dimensions == 384
    assert settings.embedding_device_policy == 'forbid'
    assert settings.embedding_remote_url == 'http://127.0.0.1:8102/embed'
    assert settings.embedding_server_port == 8102
    assert settings.embedding_server_threads == 2
    assert settings.retrieval_priority_entity_types == ['project']
    assert settings.retrieval_priority_match_mode == 'phrase_boundary'



def test_settings_load_rag_context_yaml_values(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / 'config.yaml'
    write_config(
        config_path,
        """
retrieval_priority_entity_types:
  - project
  - program
retrieval_priority_match_mode: phrase_boundary
rag_default_mode: lexical
rag_default_limit: 4
rag_context_max_chunks: 3
rag_context_max_chunks_per_document: 1
rag_context_max_chars_per_chunk: 256
rag_context_max_total_chars: 1024
rag_context_dedupe_by_document: false
rag_context_require_entity_match: true
rag_context_required_retrieval_legs:
  - vector
  - lexical
rag_context_min_fusion_score: 0.12
rag_context_max_distance: 0.33
rag_context_allowed_mime_types:
  - text/markdown
rag_context_excluded_source_uri_prefixes:
  - s3://private/
rag_context_include_matched_entities: false
rag_context_include_source_uri: false
""".strip()
        + '\n',
    )
    monkeypatch.setenv('CONTEXT_SERVICE_CONFIG_PATH', str(config_path))

    settings = Settings(_env_file=None)

    assert settings.retrieval_priority_entity_types == ['project', 'program']
    assert settings.retrieval_priority_match_mode == 'phrase_boundary'
    assert settings.rag_default_mode == 'lexical'
    assert settings.rag_default_limit == 4
    assert settings.rag_context_max_chunks == 3
    assert settings.rag_context_max_chunks_per_document == 1
    assert settings.rag_context_max_chars_per_chunk == 256
    assert settings.rag_context_max_total_chars == 1024
    assert settings.rag_context_dedupe_by_document is False
    assert settings.rag_context_require_entity_match is True
    assert settings.rag_context_required_retrieval_legs == ['vector', 'lexical']
    assert settings.rag_context_min_fusion_score == 0.12
    assert settings.rag_context_max_distance == 0.33
    assert settings.rag_context_allowed_mime_types == ['text/markdown']
    assert settings.rag_context_excluded_source_uri_prefixes == ['s3://private/']
    assert settings.rag_context_include_matched_entities is False
    assert settings.rag_context_include_source_uri is False
