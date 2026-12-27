# 08 — Advanced retrieval

## Learning outcomes

- Improve difficult queries without hiding changes to user intent.
- Combine candidate generation, reranking, and context selection.
- Keep every transformation observable and reversible.

## Query understanding

Query rewriting can resolve abbreviations, add domain terminology, or split a compound request into sub-questions. Preserve the original query and record each rewrite. Do not let a rewrite introduce unsupported assumptions or broaden access scope. For multi-part questions, retrieve evidence for each sub-question and track coverage before answering.

## Candidate generation and reranking

Use a fast first stage to retrieve a generous candidate set, then apply a more precise ranker to a smaller set. Candidate sources can include sparse search, dense search, metadata lookup, and trusted APIs. Reciprocal-rank fusion is one simple score-agnostic way to combine rankings; learned rerankers can improve ordering at additional latency and compute cost.

## Context selection

Deduplicate overlapping chunks, diversify across documents when useful, and preserve parent section context. A maximal-marginal-relevance-style selection can balance query relevance and novelty. Stop when the token budget is reached, but avoid truncating a passage in the middle of a critical condition.

## Failure analysis

Record which stage changed the ranking: normalized query, filters, first-stage candidates, reranked order, and final selected context. This makes it possible to distinguish a query interpretation problem from an index miss or a context-budget problem.

## Exercise

Design a two-stage retrieval plan for a question combining a general procedure with a specific equipment code. Explain how you would fuse sparse and dense results, and how you would test that the procedure remains within the user's authorization scope.
