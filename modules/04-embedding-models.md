# 04 — Embedding models

## Learning outcomes

- Describe how dense embeddings support semantic similarity search.
- Distinguish embedding quality from index and ranking behavior.
- Plan model changes without mixing incompatible vector spaces.

## Dense and sparse representations

Dense embedding models map text to vectors whose geometry is intended to reflect semantic relationships. They can match paraphrases that share few exact terms, but they may blur rare identifiers, exact version strings, or specialized vocabulary. Sparse methods such as BM25 emphasize term overlap and often work well for exact names and codes. Hybrid retrieval combines these complementary signals, provided scores are normalized or fused deliberately.

An embedding is meaningful only in the model's vector space. Record model name, revision, dimensions, preprocessing configuration, and normalization behavior with the index. Do not compare vectors from different models as if they were interchangeable. A model upgrade typically requires a parallel index, evaluation, and controlled cutover.

## Query/document asymmetry

Some models use different prompts or encoders for queries and passages. Apply the documented task-specific encoding consistently. Avoid accidental differences such as lowercasing only at query time or truncating long documents before embedding without recording that policy.

## Evaluation before selection

Build a set of realistic queries with relevant passage IDs. Compare candidate models on recall at a useful `k`, ranking quality, latency, throughput, memory, language coverage, and operational constraints. Evaluate queries containing abbreviations, product codes, misspellings, and paraphrased concepts. A benchmark should include hard negatives, not only obvious matches.

## Exercise

Create five questions about the synthetic operations corpus: one with exact terminology, two paraphrases, one rare code, and one question whose answer is absent. Predict where sparse, dense, and hybrid retrieval may differ, then test those predictions.
