# 05 — Vector search and indexes

## Learning outcomes

- Select a vector index configuration using measured retrieval and resource requirements.
- Apply metadata filters without weakening authorization.
- Describe the operational role of a vector database such as Weaviate without coupling the application to it.

## Similarity is not relevance

Cosine similarity, dot product, and Euclidean distance have different assumptions. Normalize vectors only when the chosen model and metric expect it. Approximate nearest-neighbor indexes trade search accuracy for speed and memory; measure recall against an exact-search baseline on a representative sample before tuning index parameters.

Metadata filters can constrain search by document type, language, version, or tenant. Authorization filters are security boundaries: derive them from a trusted identity context, never from user-supplied query text or a model-generated plan. Apply access checks before candidate text reaches an unauthorized prompt or log.

## Vector database adapter

Hide storage-specific operations behind a small interface: upsert records, search with filters, delete by source/version, and report index state. A Weaviate-backed implementation, for example, can map these operations to a collection schema, vector configuration, and filtered near-neighbor query. Keep schema creation and migration in deployment code, not in the request path. Pin the intended collection and vectorizer behavior so an implicit server-side vectorizer does not change indexing semantics unexpectedly.

The same retrieval contract should be testable with an in-memory implementation. This enables unit tests without a running database and makes backend changes a measurable choice rather than an application rewrite.

## Lifecycle controls

Track collection schema versions, embedding revisions, record counts, and last successful ingestion time. Test deletion and access-filter behavior explicitly. For high-availability systems, define how writes, replicas, backups, and index rebuilds affect freshness and recovery objectives.

## Exercise

Propose a schema for a fictional equipment handbook. Include fields required for passage text, source version, section path, and authorization scope. Explain which fields should be indexed for filtering and which should never be exposed to end users.
