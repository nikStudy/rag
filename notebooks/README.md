# Interactive RAG notebooks

These notebooks are independently authored lessons that pair explanations with executable Python examples. They use synthetic data and the Python standard library so the core exercises run without model-provider credentials or a vector database.

Each lesson is a complete project, not a collection of unrelated snippets. The sequence carries the operations-assistant example forward: ingest its source, preserve structure and provenance, choose chunking and embeddings, retrieve with a portable vector/hybrid boundary, ground a Groq-ready answer, evaluate it, add bounded agent and vision stages, and finish with production controls and a capstone.

Open the notebooks in sequence for a full learning path. Run cells top-to-bottom; each one builds, tests, and evaluates its project. All lessons read the companion `rag-datasets` repository cloned beside this repository.

Each lesson contains multiple explanation, implementation, and exercise cells. To rebuild the notebooks from their checked-in authoring source, run `python3 tools/build_notebooks.py` from the repository root.

| Notebook | Concepts |
| --- | --- |
| [01 — RAG foundations](01_rag_foundations.ipynb) | End-to-end architecture, retrieval boundaries, evidence and abstention |
| [02 — Content ingestion](02_content_ingestion_markdown.ipynb) | Markdown headings, normalization, metadata, provenance and idempotency |
| [03 — Chunking](03_chunking_strategies.ipynb) | Boundary-aware chunks, overlap, parent context and sizing |
| [04 — Embeddings](04_embedding_models.ipynb) | Dense and sparse representations, similarity and model-space versioning |
| [05 — Vector search](05_vector_search_weaviate.ipynb) | Similarity metrics, hybrid search, filters, index lifecycle and Weaviate patterns |
| [06 — Grounded prompting](06_grounded_prompting.ipynb) | Evidence formatting, injection resistance, citations and abstention |
| [07 — Evaluation](07_rag_evaluation.ipynb) | Recall, precision, MRR, nDCG, answer support and regression sets |
| [08 — Advanced retrieval](08_advanced_retrieval.ipynb) | Query planning, reciprocal-rank fusion, reranking and diversity |
| [09 — Agentic RAG](09_agentic_rag.ipynb) | Bounded tool loops, allowlists, authorization and stop conditions |
| [10 — Vision and multimodal RAG](10_vision_multimodal_rag.ipynb) | OCR, captions, visual evidence, manifests and multimodal evaluation |
| [11 — Production operations](11_production_operations.ipynb) | Observability, freshness, deletion, privacy and rollout controls |
| [12 — Capstone](12_capstone.ipynb) | End-to-end retrieval over the synthetic companion corpus |

The Weaviate notebook explains portable integration patterns and a provider adapter boundary. Connecting to a live service is optional and requires installing a compatible client and configuring that service separately.

## Optional hosted providers

The lessons include guarded Groq, Tavily, and LangSmith adapters in `examples/provider_integrations.py`. Install the optional notebook dependencies with:

```bash
python3 -m pip install -r requirements-notebooks.txt
```

Copy `.env.example` to `.env` and configure only the providers you intend to exercise:

- `GROQ_API_KEY` for hosted text generation and vision calls when an approved image URL is supplied.
- `TAVILY_API_KEY` for live, authorized web search in agentic examples.
- `LANGSMITH_API_KEY` and `LANGSMITH_TRACING=true` for evaluation and agent traces.
- `RUN_HOSTED_CALLS=true` to explicitly enable billable Groq/Tavily calls; the default is `false`.

Every hosted call is opt-in. Local project workflows run without credentials and use fictional evidence. The multimodal fixture contains descriptions and OCR, not image files; supply only an approved public synthetic image URL to exercise vision generation.
