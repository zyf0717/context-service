# Entity-Aware Ingestion Workflow

## Purpose

This document describes the backend workflow implemented in the repo today for manifest-driven entity-aware retrieval.

The goal is to support queries that resolve through canonical entities and aliases even when the source document does not literally contain the queried name, while keeping project-specific context out of the repo.

Current implementation boundaries:

- entity manifests are provided at runtime by operators
- document-to-entity links are provided through the same manifest flow
- lexical/entity recall is derived from confirmed manifest data only
- entity annotation, LLM proposal, and review workflows are explicitly out of scope

---

## Implemented Workflow

```text
ingest document
→ store normalized document
→ chunk document
→ generate embeddings
→ ingest external entity manifest
→ link documents to canonical entities
→ rebuild lexical/entity search index
→ query with semantic, lexical, or hybrid retrieval
```

---

## Core Design Principles

The repo stores generic retrieval mechanics, not project context.

The authoritative entity dictionary comes from runtime/operator manifests, not from checked-in seed data.

The backend never mutates canonical chunk content to inject entity aliases. Entity-aware recall is built through derived search text and document-entity links.

---

## Main Objects

### Source File

Represents the ingested source path or file identity.

```text
source_file
- id
- source_type
- source_uri
- display_name
- created_at
- updated_at
```

### Document

Represents the normalized searchable document.

```text
document
- id
- source_file_id
- content_hash
- mime_type
- title
- normalized_content
- source_metadata
- created_at
```

### Chunk

Represents the retrieval unit.

```text
chunk
- id
- document_id
- chunk_index
- content
- char_start
- char_end
- token_count
- citation_label
```

### Embedding

Represents dense vector retrieval state.

```text
embedding
- id
- chunk_id
- embedding_model
- dimensions
- embedding_values
- created_at
```

### Entity

Represents a canonical named thing used for retrieval-time resolution.

```text
entity
- id
- entity_type
- canonical_key
- display_name
- description
- entity_metadata
- created_at
- updated_at
```

### Entity Alias

Represents a query form that resolves to an entity.

```text
entity_alias
- id
- entity_id
- alias_text
- normalized_alias
- match_mode
- priority
- source
- created_at
```

Current MVP rule:

```text
match_mode = exact only
```

### Document Entity Link

Represents a confirmed relation between an ingested document and a canonical entity.

```text
document_entity
- document_id
- entity_id
- relation_type
- weight
- source
- created_at
```

Current supported relation types:

```text
primary
related
about
```

### Chunk Search Index

Represents derived lexical retrieval state.

```text
chunk_search_index
- chunk_id
- document_id
- search_text
- search_vector
- updated_at
```

---

## Step-by-Step Backend Flow

## 1. Ingest Document

The operator ingests one file or a directory through the CLI.

```bash
context-service ingest-local-file <path>
```

Current supported file types:

```text
.md
.markdown
.txt
.pdf
.docx
.pptx
```

Platform responsibilities:

- normalize extracted text
- compute stable content hash
- create `source_file`, `document`, `chunk`, and `embedding` rows

Output:

```text
document persisted
chunk rows persisted
embedding rows persisted
```

---

## 2. Ingest External Entity Manifest

The operator loads canonical entities, aliases, and optional document links from an external YAML manifest.

```bash
context-service ingest-entity-manifest /path/to/entity-manifest.yaml
```

A fully commented generic template lives at `docs/entity_manifest.template.yaml`.

Manifest shape:

```yaml
entities:
  - key: entity_one
    type: project
    display_name: Entity One
    description: Generic placeholder entity.
    aliases:
      - ENTITY_ONE
      - entity one

document_links:
  - source_uri: file:///absolute/path/to/doc.md
    entities:
      - key: entity_one
        relation_type: primary
        weight: 1.0
```

Platform responsibilities:

- validate YAML schema
- normalize entity keys into canonical lowercase underscore form
- normalize aliases into exact-match lookup text
- upsert entities by `canonical_key`
- upsert aliases by normalized alias
- reject cross-entity alias collisions
- resolve documents by `source_uri`
- upsert document/entity links idempotently

Output:

```text
entity dictionary persisted
document links persisted
```

---

## 3. Rebuild Derived Search Index

The operator rebuilds lexical/entity search state after manifest ingest.

```bash
context-service rebuild-search-index
context-service rebuild-search-index --document-id <document_id>
```

Derived search text includes:

```text
chunk.content
document.title
source_file.display_name
source_file.source_uri
linked entity display names
linked entity aliases
```

Important rule:

```text
chunk.content and document.normalized_content are never mutated
```

Output:

```text
chunk_search_index refreshed
```

---

## 4. Query Retrieval Surface

The service supports three retrieval modes.

CLI:

```bash
context-service query-similar --query "entity one" --mode semantic
context-service query-similar --query "entity one" --mode lexical
context-service query-similar --query "entity one" --mode hybrid --debug
```

HTTP:

```json
{
  "query": "entity one",
  "limit": 5,
  "mode": "hybrid",
  "debug": true
}
```

Query flow:

```mermaid
flowchart TD
    A[Normalize and validate request] --> B[Resolve exact aliases and priority phrase matches]
    B --> C{Priority entity scope found?}
    C -->|Yes| D[Compute union of linked project documents]
    C -->|No| E[Keep retrieval unscoped]
    D --> F[Build document-level entity enrichment context]
    E --> F
    F --> G{Mode-aware candidate retrieval}
    G --> H[Scoped or unscoped vector candidates]
    G --> I[Scoped or unscoped lexical candidates]
    G --> J[Scoped entity-linked candidates for hybrid]
    H --> K[Shared ranking or passthrough stage]
    I --> K
    J --> K
    K --> L[Shape RetrievedChunk results with diagnostics]
```

Current pipeline behavior:

- semantic mode stays vector-only unless a priority entity phrase match scopes retrieval to linked documents
- lexical mode preserves exact-entity recall and additionally scopes to linked priority-entity documents when priority matches are found
- hybrid mode combines vector, lexical, and entity-linked candidates inside the same priority document scope when one is present
- queries with no matched entities follow the existing unscoped retrieval path
- entity boosts remain bounded to reduce double-counting
- final result shaping propagates matched canonical keys for linked documents, including vector-only hybrid hits

---

## Matching Rules

The current retrieval rules keep exact matching for general entities but allow scoped priority phrase matches.

```text
entity key normalization: lowercase underscore canonical form
general alias resolution: exact normalized text only
priority entity scoping: normalized whole-phrase match anywhere in the query
no prefix matching
no regex matching
no fuzzy matching
```

This keeps non-priority entities strict while allowing configured priority entity types such as `project` to scope retrieval from longer user queries.

---

## Out Of Scope

Not implemented in the repo today:

- LLM annotation proposal
- annotation review tasks
- annotation commit workflows
- review UI
- upload API/UI
- background workers for manifest ingest or index rebuild
- checked-in project manifests or project-specific entity data

---

## Repo Hygiene Rule

Project context must stay out of the repo.

That means:

- no checked-in real entity manifests
- no checked-in project aliases
- no checked-in document/entity mappings
- tests and examples use only neutral synthetic placeholders

---

## Minimal Success Path

```bash
context-service db init
context-service ingest-local-file ./docs-or-data
context-service ingest-entity-manifest /external/path/entity-manifest.yaml
context-service rebuild-search-index
context-service query-similar --query "entity one" --mode hybrid --debug
```

Expected behavior:

- exact aliases resolve to the correct canonical entity
- priority entity phrases inside longer queries can scope retrieval to linked documents
- linked documents are retrievable even if the document body omits the alias text
- queries with no matched entities still run through normal unscoped retrieval
- lexical and hybrid retrieval add explicit entity-aware recall
