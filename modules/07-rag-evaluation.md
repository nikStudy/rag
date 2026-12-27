# 07 — RAG evaluation

## Learning outcomes

- Build a reusable evaluation set with passage-level relevance labels.
- Diagnose retrieval and generation failures separately.
- Report uncertainty and operational costs alongside quality metrics.

## Test set design

Each example should include a question, expected evidence IDs, an answerability label, and—where appropriate—an acceptable answer rubric. Cover common requests, paraphrases, exact identifiers, multi-hop questions, stale or conflicting content, and questions that cannot be answered from the corpus. Keep evaluation fixtures separate from training or prompt examples when leakage would distort results.

## Retrieval measures

- **Recall@k:** fraction of known relevant passages present in the top `k`.
- **Precision@k:** fraction of retrieved passages judged relevant.
- **MRR:** reciprocal rank of the first relevant passage.
- **nDCG:** graded ranking quality when relevance has multiple levels.

These metrics answer different questions. High recall with low precision may overfill context; high precision with low recall may miss the one critical passage. Always inspect per-query results and report the corpus and index version.

## Answer measures

Assess correctness, completeness, citation validity, and support from cited evidence. Exact string match is useful for constrained outputs but inadequate for general explanations. Human review remains important for nuanced claims. Automated judges can help triage at scale, but must be calibrated on examples reviewed by people and should not be the only quality gate.

## Operational measures

Track end-to-end and per-stage latency, token usage, retrieval volume, error rate, index freshness, and cost per successful answer. Evaluate changes on a fixed holdout set and run a canary before broad rollout. Preserve examples of regressions so they become permanent tests.

## Exercise

Label the companion evaluation questions with relevant passage IDs. Compute recall@3 by hand for three candidate rankings and explain which failure requires a change to chunking, retrieval, or generation.
