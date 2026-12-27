# 03 — Chunking strategies

## Learning outcomes

- Choose a chunking strategy based on content structure and question type.
- Explain the trade-off among passage size, retrieval precision, and context overhead.
- Test overlap and boundary behavior rather than selecting parameters by intuition.

## Boundaries carry meaning

Fixed token windows are easy to implement, but they can split a definition from its qualification or separate a procedure from its prerequisite. Structure-aware splitting uses headings, paragraphs, list boundaries, table rows, or code blocks first, then applies a size limit to unusually long sections. A chunk should be understandable when retrieved on its own; include a short section path or title when the body depends on surrounding context.

Overlap can preserve continuity across boundaries, but excessive overlap creates near-duplicate results and wastes context. Begin with no overlap or a small measured overlap, then evaluate questions whose evidence crosses a boundary. Prefer parent-child retrieval when small passages retrieve precisely but answers require a larger surrounding section.

## Practical chunk record

Store a stable `chunk_id`, `document_id`, source version, ordinal position, heading path, body text, and any access-control metadata. IDs should be deterministic for an unchanged document version. Keep the original document offsets when feasible so citations can point back to a precise location.

## Tuning procedure

1. Establish a baseline using paragraph or heading boundaries.
2. Measure chunk length distributions and empty or oversized chunks.
3. Run representative queries and label whether the required evidence was retrieved.
4. Compare size and overlap settings using the same query set.
5. Inspect failures manually; do not optimize only for a single aggregate score.

## Exercise

Take a procedure with a prerequisite, three steps, and an exception. Produce candidate chunks with (a) fixed windows and (b) structure-aware boundaries. Write a test that verifies the exception remains associated with the step it modifies.
