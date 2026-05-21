# Retrieval API

This document covers the two implemented retrieval endpoints exposed by the FastAPI service under the default `/api` prefix:

- `POST /api/retrieve`
- `POST /api/retrieve/context`

Generated API schema remains available from the running service:

- OpenAPI UI: `/docs`
- ReDoc: `/redoc`

## `POST /api/retrieve`

Returns retrieved chunks directly.

Request body:

```json
{
  "query": "stable retrieval",
  "limit": 10,
  "mode": "hybrid",
  "debug": false
}
```

Supported fields:

- `query`: required non-empty string.
- `limit`: optional integer from `1` to `50`. Defaults to `10`.
- `mode`: optional retrieval mode. Allowed values are `semantic`, `lexical`, and `hybrid`. Defaults to `hybrid`.
- `debug`: optional boolean. Defaults to `false`.

Response shape highlights:

- `query`
- `limit`
- `mode`
- `results`
- `entity_dictionary`

`entity_dictionary` is keyed by canonical entity key and deduplicated across returned hits in first-seen order. Each entry includes:

- `type`
- `display_name`
- `description`

Each item in `results` includes chunk and provenance data such as:

- `chunk_id`
- `chunk_index`
- `content`
- `citation_label`
- `distance`
- `document_id`
- `mime_type`
- `source_uri`
- `title`
- `retrieval_legs`
- `matched_entities`
- `vector_rank`
- `lexical_rank`
- `entity_rank`
- `fusion_score`
- `debug`

## `POST /api/retrieve/context`

Builds a grounded context payload for downstream RAG-style prompting.

Request body:

```json
{
  "query": "stable retrieval",
  "limit": 8,
  "mode": "hybrid",
  "debug": false,
  "filters": {
    "max_chunks": 6,
    "max_chunks_per_document": 2,
    "max_chars_per_chunk": 700,
    "max_total_chars": 3500,
    "dedupe_by_document": true,
    "require_entity_match": false,
    "required_retrieval_legs": [],
    "min_fusion_score": null,
    "max_distance": null,
    "allowed_mime_types": [],
    "excluded_source_uri_prefixes": []
  }
}
```

Supported top-level fields:

- `query`: required non-empty string.
- `limit`: optional integer from `1` to `50`. This is the number of chunks fetched before post-filtering. If omitted, the service uses `rag_default_limit`, currently `8`.
- `mode`: optional retrieval mode. Allowed values are `semantic`, `lexical`, and `hybrid`. If omitted, the service uses `rag_default_mode`, currently `hybrid`.
- `debug`: optional boolean. Defaults to `false`.
- `filters`: optional object. Omitted fields inherit the configured `rag_context_*` defaults.

Supported `filters` fields:

- `max_chunks`: maximum number of context blocks returned after filtering.
- `max_chunks_per_document`: cap on kept chunks from the same document.
- `max_chars_per_chunk`: maximum excerpt length per returned chunk.
- `max_total_chars`: maximum combined excerpt length across all returned chunks.
- `dedupe_by_document`: if `true`, keeps only the first kept chunk per document.
- `require_entity_match`: if `true`, drops chunks without matched entities.
- `required_retrieval_legs`: every kept chunk must include all listed legs. Allowed values are `vector`, `lexical`, and `entity`.
- `min_fusion_score`: minimum fusion score threshold.
- `max_distance`: maximum vector distance threshold.
- `allowed_mime_types`: allowlist of MIME types.
- `excluded_source_uri_prefixes`: drops chunks whose `source_uri` starts with any listed prefix.

Current default filter values from `config.yaml`:

- `rag_context_max_chunks: 6`
- `rag_context_max_chunks_per_document: 2`
- `rag_context_max_chars_per_chunk: 700`
- `rag_context_max_total_chars: 3500`
- `rag_context_dedupe_by_document: true`
- `rag_context_require_entity_match: false`

Response shape highlights:

- `query`
- `mode`
- `retrieval_limit`
- `context_blocks`
- `context_text`
- `grounded_user_message`
- `matched_entities`
- `citations`
- `truncated`
- `applied_filters`

`context_text` starts with a readable `Entity dictionary:` section when the final kept context blocks reference manifest-backed entities. The section is deduplicated by canonical entity key and only includes entities from blocks that survive post-filtering and caps.

Notes:

- `retrieval_limit` is the pre-filter fetch size, not the final number of returned context blocks.
- String-list filter fields are normalized by trimming whitespace and removing duplicates.
- Source URIs and matched entities may appear in rendered context depending on runtime settings.
- The `Entity dictionary:` prefix is also included at the start of `grounded_user_message` because that payload embeds `context_text`.
