# 12 — Capstone: a grounded knowledge assistant

## Goal

Design and implement a small assistant over the synthetic operations corpus in the companion data repository. The capstone is complete when another engineer can reproduce the index, inspect retrieved evidence, run the evaluation set, and understand the system's limitations.

## Deliverables

1. A source-to-index data contract with stable document and passage identifiers.
2. A baseline retriever and a documented plan for a dense or hybrid alternative.
3. A prompt/output contract that supports citations and abstention.
4. A test set with answerable, unanswerable, and multi-evidence questions.
5. A short evaluation report covering retrieval, answer support, latency, and known gaps.
6. An operational design covering authorization, updates, deletion, monitoring, and rollback.

## Suggested milestones

**Milestone A — inspect data.** Validate the JSONL schema, record counts, text lengths, and metadata distributions. Confirm the fixtures contain no real personal or confidential information.

**Milestone B — establish a baseline.** Run lexical retrieval and inspect top results for every evaluation query. Save the query, ranked passage IDs, scores, and expected evidence.

**Milestone C — improve one stage.** Change chunking, query normalization, ranking, or context selection—not all at once. Compare against the unchanged baseline.

**Milestone D — add grounded generation.** Integrate a chosen model behind a narrow adapter. Preserve evidence IDs, require citations, validate the response, and measure unsupported claims.

**Milestone E — production review.** Simulate a document update and deletion, test authorization filters, and explain recovery from a partial index failure.

## Review rubric

- Is every factual answer traceable to selected evidence?
- Does the system abstain when the evidence is missing or contradictory?
- Can unauthorized content enter retrieval context through filters or caches?
- Are source updates and deletions reflected in the index?
- Are quality and cost measured on a fixed, versioned evaluation set?
- Can each major component be replaced without rewriting unrelated stages?
