# Retrieval-Augmented Generation Workshop

An original, hands-on learning workspace for designing, building, evaluating, and operating retrieval-augmented generation (RAG) systems. The material is organized as a progressive course: begin with a transparent lexical baseline, then replace individual components with embedding models, vector search, generation models, and production services.

The examples are provider-neutral and use fictional content. The minimal runnable baseline uses only the Python standard library; model and database integrations are described as replaceable interfaces rather than required vendor dependencies.

## Learning path

| Module | Topic | Outcome |
| --- | --- | --- |
| [01](modules/01-rag-foundations.md) | RAG foundations | Draw the request-to-answer path and identify where evidence enters |
| [02](modules/02-content-ingestion.md) | Content ingestion and Markdown | Normalize source documents without losing provenance |
| [03](modules/03-chunking-strategies.md) | Chunking | Choose boundaries and overlap from the task and document structure |
| [04](modules/04-embedding-models.md) | Embeddings | Compare dense, sparse, and hybrid representations |
| [05](modules/05-vector-search-and-indexes.md) | Vector search and indexes | Build a retrieval layer with filters and lifecycle controls |
| [06](modules/06-grounded-prompting.md) | Prompting and grounding | Produce answers that stay within retrieved evidence |
| [07](modules/07-rag-evaluation.md) | Evaluation | Measure retrieval quality, answer quality, and operational cost |
| [08](modules/08-advanced-retrieval.md) | Advanced retrieval | Add query planning, reranking, and context selection |
| [09](modules/09-agentic-rag.md) | Agentic RAG | Bound tool-using retrieval loops with explicit controls |
| [10](modules/10-vision-and-multimodal-rag.md) | Vision and multimodal RAG | Index and retrieve text alongside visual evidence |
| [11](modules/11-production-operations.md) | Production operations | Monitor quality, protect data, and manage index updates |
| [12](modules/12-capstone.md) | Capstone | Assemble and defend an end-to-end design |

## Interactive notebooks

The [`notebooks/`](notebooks/README.md) directory contains runnable, original Jupyter lessons aligned to the learning path. They cover the same broad RAG subject areas—Markdown ingestion, embeddings, vectors, prompting, evaluation, agentic and vision RAG, and Weaviate patterns—without copying another repository's text or implementation. The lessons use synthetic examples and standard-library Python; external model and database connections are optional extension exercises.

Open a notebook from this repository in Jupyter Lab or Notebook. The capstone also reads the companion `rag-datasets` repository when it is cloned beside this repository.

## Run the local baseline

Clone the companion data repository beside this repository, then run:

```bash
python3 examples/minimal_rag.py \
  --data ../rag-datasets/corpus/operations_handbook.jsonl \
  --query "How long should a service interruption be recorded?"
```

The example performs JSONL loading, deterministic chunking, BM25-style lexical retrieval, and evidence-only context assembly. It deliberately does not invent a model-generated answer: it prints ranked passages and their stable document identifiers so each stage can be inspected.

Run its focused tests with:

```bash
python3 -m unittest discover -s tests -v
```

## Optional provider-backed lessons

The notebooks include guarded Groq generation and vision adapters, Tavily search, and LangSmith tracing. Copy `.env.example` to `.env`, install `requirements-notebooks.txt`, and provide only the API keys you use. Synthetic prompts and datasets contain no real personal or confidential information.

## Repository map

- `modules/` contains the course material and exercises.
- `notebooks/` contains interactive, runnable lessons for the course concepts.
- `examples/` contains small, runnable reference implementations.
- `tests/` verifies the baseline's data and retrieval behavior.
- The companion `rag-datasets` repository holds synthetic corpora, schemas, and evaluation fixtures separately from application code.

## Design principles

1. Treat retrieval as a measurable subsystem, not a prompt trick.
2. Preserve source identifiers and metadata through every transformation.
3. Make evidence visible and citations traceable to retrieved passages.
4. Keep model, embedding, and vector-store choices behind narrow interfaces.
5. Prefer small, reproducible evaluations before increasing system complexity.
6. Use synthetic examples and never place real personal or confidential data in the workshop fixtures.
