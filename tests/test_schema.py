from context_service.db import Base


def test_minimum_context_tables_are_registered() -> None:
    assert {
        "source_files",
        "documents",
        "chunks",
        "embeddings",
        "entities",
        "entity_aliases",
        "document_entities",
        "chunk_search_index",
    } <= set(Base.metadata.tables)
