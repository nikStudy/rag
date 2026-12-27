# 11 — Production operations

## Learning outcomes

- Operate ingestion and serving as separate, observable workloads.
- Define freshness, reliability, and rollback expectations.
- Protect the full retrieval path rather than only the generation endpoint.

## Deployment boundaries

Separate ingestion credentials and permissions from query-serving credentials. Use least privilege for source connectors, embedding services, vector stores, and model endpoints. Keep secrets in a managed secret store and never include them in prompts, logs, fixtures, or repository history. Make configuration explicit and validate it at startup.

## Freshness and recovery

Define a service-level objective for source-to-index freshness. Track ingestion lag, failed documents, deleted records, embedding queue depth, and index version. Use checkpoints and idempotent jobs so interrupted ingestion can resume. Document how to rebuild an index, verify record counts, and switch traffic back if a migration regresses quality.

## Observability

Instrument stage-level latency and errors. Use trace IDs to join request stages, but minimize retained user content. Monitor retrieval distribution shifts, no-result rates, citation failures, model refusals, cost, and user feedback. Alert on actionable symptoms rather than raw volume alone.

## Security and governance

Enforce document permissions at retrieval time and test for cross-scope leakage. Define retention and deletion behavior for source text, chunks, vectors, prompts, and caches. Treat retrieved content as untrusted input and validate generated output before rendering or passing it to another system.

## Exercise

Write a release checklist for changing the embedding model. Include parallel index construction, evaluation thresholds, traffic canary, rollback trigger, and cleanup of the prior index.
