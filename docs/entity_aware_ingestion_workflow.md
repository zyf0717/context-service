# Human-in-the-Loop Entity-Aware Ingestion Workflow

## Purpose

This document defines a streamlined ingestion workflow for turning uploaded documents into retrieval-ready, entity-aware context.

The goal is to support entity-aware retrieval — for example, queries such as `PROJECT_NAME` — even when the uploaded document does not literally contain that entity name, by linking documents to confirmed entities, aliases, and metadata during ingestion.

The workflow combines:

- document normalization
- chunking
- vector embedding
- LLM-assisted entity proposal
- human review
- entity/alias dictionary updates
- lexical/entity search indexing
- hybrid retrieval

---

## High-Level Workflow

```text
upload document
→ store raw + normalized document
→ chunk document
→ run embedding job and annotation proposal job in parallel
→ user reviews proposed entities
→ platform commits confirmed entities and document links
→ rebuild lexical/entity search index
→ mark document retrieval_ready
→ hybrid retrieval uses vector + lexical + entity-aware retrieval
```

---

## Core Design Principle

The LLM proposes candidate annotations.
The user confirms them.
The platform commits only confirmed metadata.

The LLM must not directly mutate the authoritative entity dictionary.

---

## Main Objects

### Source File

Represents the uploaded original file.

```text
source_file
- id
- source_type
- source_uri
- display_name
- raw_storage_uri
- uploaded_at
- created_by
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
- vector_index_status
- annotation_status
- search_index_status
- retrieval_status
- created_at
```

Suggested status values:

```text
vector_index_status: pending | running | complete | failed
annotation_status: pending | proposed | reviewed | committed | skipped | failed
search_index_status: pending | running | complete | failed
retrieval_status: provisional | retrieval_ready | blocked | failed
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

Represents a canonical named thing that can be queried, filtered, or used for disambiguation.

```text
entity
- id
- entity_type
- canonical_key
- display_name
- description
- metadata
- importance
- created_at
- updated_at
```

Examples:

```text
project
repo
dataset
person
organization
system
study
shorthand
internal_concept
```

### Entity Alias

Represents names or query forms that should resolve to an entity.

```text
entity_alias
- id
- entity_id
- alias_text
- normalized_alias
- match_mode
- priority
- source
```

Suggested `match_mode` values:

```text
exact
phrase
token
regex
```

Default should be `exact`.

### Document Entity Link

Represents a confirmed relationship between a document and an entity.

```text
document_entity
- document_id
- entity_id
- relation_type
- weight
- source
- created_at
```

Suggested `relation_type` values:

```text
primary
mentions
source_project
related
owner
about
```

### Annotation Review Task

Represents an LLM-generated review payload awaiting user action.

```text
annotation_review_task
- id
- document_id
- status
- candidate_payload
- user_response_payload
- created_at
- reviewed_at
- committed_at
```

Suggested status values:

```text
pending
ready_for_review
reviewed
committed
skipped
failed
```

---

## Step-by-Step Workflow

## 1. User Uploads Document

The user uploads a document through UI, CLI, or API.

Supported first-version sources:

```text
local file
uploaded file
directory ingestion
```

Supported first-version file types:

```text
.md
.markdown
.txt
.pdf
.docx
.pptx
```

### Platform responsibilities

- Accept file.
- Store raw file.
- Capture filename, path, title, MIME type, and upload metadata.
- Create `source_file` row.
- Start ingestion transaction or background job.

### Output

```text
source_file created
document ingestion pending
```

---

## 2. Platform Stores Raw File and Normalized Document

The platform extracts text, normalizes it, computes content hash, and stores the normalized document.

### Normalization should include

```text
remove BOM
normalize line endings
normalize unicode
extract readable text from binary documents
preserve title/source metadata
compute stable content hash
```

### Stored fields

```text
raw file location
normalized_content
content_hash
mime_type
title
source_metadata
```

### Output

```text
document created
document.retrieval_status = provisional
document.vector_index_status = pending
document.annotation_status = pending
document.search_index_status = pending
```

---

## 3. Platform Chunks Document

The platform chunks the normalized document into retrieval units.

### Chunking requirements

- Preserve chunk order.
- Preserve character offsets where possible.
- Generate citation labels.
- Keep chunks faithful to source content.
- Do not inject entity aliases into canonical chunk content.

### Output

```text
chunks created
citations available
```

---

## 4. Platform Starts Two Parallel Jobs

After chunk creation, two jobs can run in parallel:

```text
A. embedding job
B. annotation proposal job
```

These jobs do not need to block each other.

---

## 4A. Embedding Job

The embedding job handles dense vector retrieval state.

### Tasks

```text
load chunks
embed chunk content
validate embedding model/dimensions
store vector rows
mark vector_index_status = complete
```

### Failure handling

If embedding fails:

```text
vector_index_status = failed
retrieval_status remains provisional or failed
store error metadata
```

### Output

```text
vector rows persisted
semantic retrieval possible
```

Important: semantic retrieval may be technically possible at this stage, but the document should not be considered fully retrieval-ready until entity/lexical indexing is complete or explicitly skipped.

---

## 4B. Annotation Proposal Job

The annotation proposal job asks an LLM to identify entities that may need user clarification.

### Input to LLM

```text
document title
filename
path/source URI
document-level metadata
current entity dictionary
current aliases
normalized content or chunks
chunk IDs / chunk indexes
instructions
```

### Long-document handling

For long documents, use a map-reduce flow:

```text
chunk-level candidate extraction
→ document-level merge/dedupe
→ compare against current dictionary
→ produce concise review task
```

The user should not review raw chunk-level output unless needed.

### LLM should identify

```text
project names
repo names
dataset names
system names
study names
people
organizations
acronyms
internal shorthand
ambiguous labels
terms likely to become user query anchors
terms similar to existing aliases
```

### LLM should not decide final truth

It should return candidates with evidence, confidence, and suggested action.

### Candidate output schema

```json
{
  "document_id": "uuid",
  "candidates": [
    {
      "candidate_id": "local-id",
      "surface_form": "PROJECT_NAME",
      "normalized_surface_form": "project_name",
      "candidate_type": "project",
      "reason": "Looks like a project or system name and may be used as a retrieval anchor.",
      "evidence": [
        {
          "chunk_index": 0,
          "text": "short evidence span"
        }
      ],
      "suggested_action": "create_entity",
      "possible_existing_entities": [],
      "confidence": 0.82,
      "requires_user_action": true,
      "importance": "medium"
    }
  ]
}
```

### Output

```text
annotation_review_task created
annotation_status = proposed
```

---

## 5. User Opens Review UI

The review UI presents merged, deduplicated candidates.

### UI should prioritize

```text
high-confidence entities
ambiguous matches
near-collisions with existing aliases
terms appearing in title/path/headings
repeated acronyms
candidate primary project/entity
```

### UI should hide or collapse

```text
low-importance generic terms
ordinary nouns
obvious non-entities
duplicate mentions
chunk-level repetition
```

### Suggested review card

```text
Candidate: PROJECT_NAME
Type: project
Evidence: appears in filename and 3 chunks
Possible matches:
  - SIMILAR_PROJECT_NAME
Recommended action: create new entity

Actions:
[Create entity]
[Map to existing]
[Add alias to existing]
[Ignore]
[Split]
[Merge]
[Mark important]
```

---

## 6. User Actions

The user can perform the following actions.

### Create Entity

Creates a new canonical entity.

```text
surface_form: PROJECT_NAME
canonical_key: project_name
entity_type: project
display_name: PROJECT_NAME
aliases: [PROJECT_NAME]
```

### Map to Existing Entity

Links the candidate to an existing entity.

```text
candidate surface form → existing entity_id
```

### Add Alias

Adds the candidate string as an alias to an existing entity.

```text
alias_text = PROJECT_NAME
normalized_alias = project_name
match_mode = exact
```

### Ignore

Marks candidate as not useful for retrieval.

```text
candidate status = ignored
```

Ignored candidates should remain in review provenance so they are not repeatedly surfaced.

### Mark Important

Increases weight for retrieval and review priority.

```text
entity.importance = high
document_entity.weight = higher
```

### Split Candidate

Used when the LLM incorrectly merged multiple entities.

Example:

```text
"TRACO / TRACO Weather"
→ split into project_traco and traco_weather
```

### Merge Candidates

Used when multiple surface forms refer to the same entity.

Example:

```text
"TRACO"
"Project TRACO"
"TRACO system"
→ same entity
```

---

## 7. Platform Commits User-Confirmed Metadata

After review submission, the platform commits only confirmed actions.

### Commit tasks

```text
upsert entities
upsert aliases
upsert document_entities
optionally upsert chunk_entities
store review provenance
mark annotation_status = committed
```

### Commit must be idempotent

Repeated commit should not duplicate entities, aliases, or document links.

### Provenance should store

```text
LLM proposal payload
user response payload
final committed entity IDs
ignored candidates
timestamp
reviewer identity if available
model name/version used for proposal
```

### Output

```text
entity dictionary updated
document linked to entities
annotation_status = committed
```

---

## 8. Platform Rebuilds Lexical/Entity Search Index

After entity links are committed, the platform builds derived search text.

### Search document should include

```text
chunk content
document title
source filename
source path / URI
linked entity display names
linked entity aliases
important metadata fields
```

### Important rule

Do not alter canonical chunk content.
Entity names and aliases belong in derived search/index text.

### Example

Original chunk content:

```text
This system handles participant onboarding and operational dashboards.
```

Derived search text:

```text
This system handles participant onboarding and operational dashboards.
Title: Overview
Source: overview.md
Entities: PROJECT_NAME, project_name, project-name
```

### Output

```text
chunk_search_index updated
search_index_status = complete
```

---

## 9. Document Is Marked Retrieval Ready

The document becomes retrieval-ready only when required indexing states are complete.

### Suggested readiness rule

```text
retrieval_ready if:
  vector_index_status = complete
  and search_index_status = complete
  and annotation_status in (committed, skipped)
```

If annotation is optional for some documents, allow:

```text
annotation_status = skipped
```

### Output

```text
document.retrieval_status = retrieval_ready
```

---

## 10. Hybrid Retrieval Uses All Retrieval Signals

At query time, hybrid retrieval uses:

```text
vector similarity
lexical search
entity alias matching
document/entity links
```

### Query flow

```text
query
→ normalize query
→ resolve entity aliases
→ run vector retrieval
→ run lexical retrieval
→ retrieve entity-linked candidates
→ fuse rankings
→ return chunks with diagnostics
```

### Retrieval output should include

```text
chunk content
citation
source URI
document title
matched entities
retrieval legs used
vector distance
lexical score
fusion score
debug explanation if requested
```

### Example diagnostic

```json
{
  "chunk_id": "uuid",
  "title": "overview.md",
  "matched_entities": ["project_name"],
  "retrieval_legs": ["entity", "lexical", "vector"],
  "vector_rank": 4,
  "lexical_rank": 1,
  "entity_boost": 2.0,
  "fusion_score": 0.84
}
```

---

## First-Version API Shape

### Upload

```http
POST /api/documents/upload
```

Returns:

```json
{
  "source_file_id": "uuid",
  "document_id": "uuid",
  "status": "provisional"
}
```

### Get Annotation Review Task

```http
GET /api/annotation/tasks/{document_id}
```

Returns:

```json
{
  "review_task_id": "uuid",
  "document_id": "uuid",
  "status": "ready_for_review",
  "candidates": []
}
```

### Commit Review

```http
POST /api/annotation/tasks/{review_task_id}/commit
```

Payload:

```json
{
  "actions": [
    {
      "candidate_id": "c1",
      "action": "create_entity",
      "entity_type": "project",
      "canonical_key": "project_name",
      "display_name": "PROJECT_NAME",
      "aliases": ["PROJECT_NAME"]
    }
  ]
}
```

### Retrieve

```http
POST /api/retrieve
```

Payload:

```json
{
  "query": "PROJECT_NAME",
  "limit": 5,
  "mode": "hybrid",
  "debug": true
}
```

---

## First-Version CLI Shape

A CLI-first version is recommended before a full web UI.

```bash
context-service ingest-local-file ./doc.md --propose-entities
context-service annotation-export-review <document_id> > review.yaml
context-service annotation-commit review.yaml
context-service rebuild-search-index --document-id <document_id>
context-service query-similar --query "PROJECT_NAME" --mode hybrid --debug
```

This gives a deterministic operator loop without requiring a UI immediately.

---

## Suggested File Tree Additions

```text
src/context_service/
  annotation/
    __init__.py
    entity_proposal.py
    candidate_merge.py
    review_tasks.py
    commit.py

  schemas/
    annotation.py
    entities.py

  db/
    models.py
    search_index.py

  retrieval/
    entity_resolver.py
    lexical_search.py
    hybrid_search.py
    rank_fusion.py
    types.py

  workers/
    ingestion_jobs.py
    annotation_jobs.py

docs/
  entity_annotation_workflow.md
  hybrid_retrieval.md
  entity_manifest.md

tests/
  test_annotation_proposal.py
  test_annotation_commit.py
  test_entity_resolver.py
  test_hybrid_retrieval.py
  test_document_retrieval_readiness.py
```

---

## LLM Prompt Contract

The LLM should be instructed to:

```text
Identify only entities that may require future retrieval clarification or disambiguation.
Return evidence-backed candidates only.
Prefer precision over recall.
Do not invent canonical entities.
Do not mutate the dictionary.
Compare candidates against existing aliases.
Flag near-collisions.
Return structured JSON only.
```

### Required LLM output fields

```text
surface_form
normalized_surface_form
candidate_type
reason
evidence spans
suggested action
possible existing matches
confidence
requires_user_action
importance
```

### Rejection rule

```text
No evidence span → candidate rejected.
```

---

## Entity Matching Rules

Default entity resolution should be deterministic.

```text
exact normalized alias match first
longest match wins
no prefix matching by default
boundary-aware phrase matching
ambiguous matches require user confirmation
```

---

## Failure Modes and Mitigations

### Over-Annotation

Problem:

```text
LLM flags too many generic nouns.
```

Mitigation:

```text
require retrieval relevance
prioritize title/path/repeated acronyms
collapse low-confidence candidates
allow bulk ignore
```

### Under-Annotation

Problem:

```text
LLM misses internal shorthand.
```

Mitigation:

```text
include filename/path/title
include existing dictionary
include examples
allow user to manually add entity
```

### Bad Deduplication

Problem:

```text
LLM merges distinct entities.
```

Mitigation:

```text
human review required for merges
exact alias rules
near-collision warnings
```

### Hallucinated Entity

Problem:

```text
LLM invents canonical labels.
```

Mitigation:

```text
require evidence spans
store only user-confirmed entities
keep LLM output as proposal only
```

### Partial Indexing

Problem:

```text
embedding complete but annotation/search index incomplete.
```

Mitigation:

```text
document remains provisional
retrieval_ready requires all required statuses complete
```

---

## Minimal First PR

Recommended first PR scope:

```text
Annotation proposal and review payload only.
```

Include:

```text
annotation schemas
LLM proposal interface
candidate merge/dedupe
review task persistence
CLI export of review YAML/JSON
unit tests
```

Do not include full hybrid retrieval in the first PR.

---

## Implementation Phases

### Phase 1 — Annotation Proposal

```text
add annotation schemas
add LLM proposal job
add candidate merge
add review task model
add CLI export
```

### Phase 2 — Entity Commit

```text
add entities
add aliases
add document_entities
add commit endpoint/CLI
add idempotent upserts
```

### Phase 3 — Search Index

```text
add chunk_search_index
build derived search text
include entity aliases
add rebuild command
```

### Phase 4 — Hybrid Retrieval

```text
add entity resolver
add lexical retrieval
add rank fusion
extend /api/retrieve
add diagnostics
```

### Phase 5 — UI

```text
review task list
candidate review form
merge/split controls
commit preview
status dashboard
```

---

## Acceptance Criteria

The workflow is complete when:

- [ ] A document can be uploaded and normalized.
- [ ] Chunks and embeddings are created.
- [ ] The LLM proposes evidence-backed entity candidates.
- [ ] The user can confirm, ignore, merge, split, or map candidates.
- [ ] Confirmed entities and aliases are committed idempotently.
- [ ] Documents are linked to confirmed entities.
- [ ] Search index includes entity aliases without modifying source chunk content.
- [ ] Document becomes `retrieval_ready` only after required indexing is complete.
- [ ] Querying `PROJECT_NAME` retrieves the correct document even if the body omits `PROJECT_NAME`.
- [ ] Retrieval diagnostics explain why a chunk was returned.

---

## Summary

This workflow turns ingestion into a controlled metadata-production pipeline.

The important split is:

```text
LLM = proposer
user = authority
platform = source of truth
retrieval = hybrid consumer of confirmed metadata
```

This is the right pattern for a context service that needs reliable project-aware retrieval rather than generic semantic similarity alone.
