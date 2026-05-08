# Architecture Notes

The context service is designed as a project-scoped retrieval layer rather than a shared organizational index.

## Design Principles

1. Keep each project's data isolated.
2. Normalize source content before downstream processing.
3. Preserve enough source metadata to support citations later.

## Operational Guidance

Use local sample documents during early development so the ingestion path can be verified before external connectors are added.
