from context_service.pipeline import chunk_document_content
from tests.artifacts import write_json_artifact


def test_chunk_document_content_returns_offsets_and_labels() -> None:
    content = (
        "Paragraph one has useful context.\n\n"
        "Paragraph two continues the explanation with more detail.\n\n"
        "Paragraph three closes the example."
    )

    chunks = chunk_document_content(
        content,
        citation_prefix="notes.md",
        chunk_size_chars=60,
        chunk_overlap_chars=10,
    )
    write_json_artifact(
        "chunking",
        "chunk_document_content_returns_offsets_and_labels",
        payload={
            "input": {
                "chunk_overlap_chars": 10,
                "chunk_size_chars": 60,
                "citation_prefix": "notes.md",
                "content": content,
            },
            "output": chunks,
        },
    )

    assert len(chunks) >= 2
    assert chunks[0].char_start == 0
    assert chunks[0].content == content[chunks[0].char_start : chunks[0].char_end]
    assert chunks[0].citation_label == "notes.md#chunk-1"
    assert chunks[-1].char_end <= len(content)


def test_chunk_document_content_validates_overlap() -> None:
    try:
        chunk_document_content(
            "body",
            citation_prefix="notes.txt",
            chunk_size_chars=50,
            chunk_overlap_chars=50,
        )
    except ValueError as exc:
        write_json_artifact(
            "chunking",
            "chunk_document_content_validates_overlap",
            payload={
                "input": {
                    "chunk_overlap_chars": 50,
                    "chunk_size_chars": 50,
                    "citation_prefix": "notes.txt",
                    "content": "body",
                },
                "error": str(exc),
            },
        )
        assert "smaller than chunk_size_chars" in str(exc)
    else:
        raise AssertionError("Expected chunk overlap validation to fail.")
