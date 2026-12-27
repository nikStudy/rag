# 01 — RAG foundations

## Learning outcomes

- Explain why a language model's parameters are not a dependable substitute for current, private, or auditable knowledge.
- Separate retrieval, context construction, generation, and answer validation.
- Identify the system boundaries where access control and provenance must be enforced.

## The request path

A RAG application accepts a question, optionally resolves the user's scope, retrieves candidate evidence, selects a bounded context, asks a generator to answer from that context, and returns an answer with references. Each step has its own failure modes. Retrieval can miss the right passage; context construction can omit or distort it; a generator can ignore supplied evidence; a citation can point to a document that was never used.

Keep these stages observable rather than collapsing them into one opaque function. A useful trace records a request ID, the normalized query, filters applied, candidate IDs and scores, selected evidence IDs, model configuration, latency, and final citation IDs. Do not log raw sensitive text by default.

## When retrieval helps

Retrieval is useful when answers depend on a changing knowledge collection, organization-specific documents, a need to cite sources, or a corpus too large to fit into a prompt. It is not automatically useful for arithmetic, deterministic business rules, or facts already represented in a trusted database API. A system can combine retrieval with tools, but each source should have a clear authority and freshness policy.

## A minimal architecture

1. **Ingest:** parse, normalize, classify, and version source material.
2. **Index:** split content into retrievable units and store text, vectors, and metadata.
3. **Retrieve:** apply authorization and query-time filters before ranking.
4. **Assemble:** deduplicate and fit relevant passages into a token budget.
5. **Generate:** request a constrained answer with passage-level citations.
6. **Validate:** check citation membership, output shape, and policy constraints.
7. **Observe:** measure quality, latency, cost, and failures over time.

## Exercise

For a fictional equipment-maintenance help desk, decide which questions should use a handbook, a live inventory API, or a deterministic rule. For each answer type, define what counts as authoritative evidence and how old that evidence may be.
