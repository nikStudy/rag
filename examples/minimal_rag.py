#!/usr/bin/env python3
"""A dependency-free, inspectable lexical retrieval baseline."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


WORD_RE = re.compile(r"[a-z0-9][a-z0-9_-]*", re.IGNORECASE)


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Passage:
    passage_id: str
    document_id: str
    title: str
    text: str


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in WORD_RE.finditer(text)]


def chunk_document(document: Document, chunk_size: int = 120, overlap: int = 20) -> list[Passage]:
    """Split on word boundaries while preserving a deterministic passage ID."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    words = document.text.split()
    if not words:
        return []

    step = chunk_size - overlap
    passages = []
    for start in range(0, len(words), step):
        body = " ".join(words[start : start + chunk_size]).strip()
        if body:
            ordinal = len(passages) + 1
            passages.append(
                Passage(
                    passage_id=f"{document.document_id}::p{ordinal:04d}",
                    document_id=document.document_id,
                    title=document.title,
                    text=body,
                )
            )
        if start + chunk_size >= len(words):
            break
    return passages


def load_documents(path: Path) -> list[Document]:
    documents = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                document = Document(
                    document_id=record["document_id"],
                    title=record["title"],
                    text=record["text"],
                )
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(f"invalid document at {path}:{line_number}: {error}") from error
            if not all(isinstance(value, str) for value in (document.document_id, document.title, document.text)):
                raise ValueError(f"document fields must be strings at {path}:{line_number}")
            documents.append(document)
    if not documents:
        raise ValueError(f"no documents found in {path}")
    return documents


def rank_passages(query: str, passages: Iterable[Passage], limit: int = 5) -> list[tuple[Passage, float]]:
    """Rank passages with a small BM25-style scorer for teaching and tests."""
    candidates = list(passages)
    query_terms = set(tokenize(query))
    if limit < 0:
        raise ValueError("limit must not be negative")
    if not query_terms or not candidates or limit == 0:
        return []

    tokenized = [tokenize(passage.text) for passage in candidates]
    average_length = sum(map(len, tokenized)) / len(tokenized) or 1.0
    document_frequency = {
        term: sum(term in set(words) for words in tokenized)
        for term in query_terms
    }
    k1 = 1.5
    b = 0.75
    ranked = []
    for passage, words in zip(candidates, tokenized):
        frequencies = {term: words.count(term) for term in query_terms}
        score = 0.0
        for term, frequency in frequencies.items():
            if frequency == 0:
                continue
            df = document_frequency[term]
            inverse_frequency = math.log(1 + (len(candidates) - df + 0.5) / (df + 0.5))
            denominator = frequency + k1 * (1 - b + b * len(words) / average_length)
            score += inverse_frequency * frequency * (k1 + 1) / denominator
        if score > 0:
            ranked.append((passage, score))
    ranked.sort(key=lambda result: (-result[1], result[0].passage_id))
    return ranked[:limit]


def assemble_context(results: Iterable[tuple[Passage, float]], max_characters: int = 4_000) -> str:
    """Return labeled evidence that fits a deterministic character budget."""
    if max_characters < 0:
        raise ValueError("max_characters must not be negative")
    blocks = []
    used = 0
    for passage, _score in results:
        block = f"[{passage.passage_id}] {passage.title}\n{passage.text}"
        separator = "\n\n" if blocks else ""
        remaining = max_characters - used - len(separator)
        if remaining <= 0:
            break
        if len(block) > remaining:
            break
        blocks.append(block)
        used += len(separator) + len(block)
    return "\n\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="JSONL document file")
    parser.add_argument("--query", required=True, help="question to search for")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=120, help="words per passage")
    parser.add_argument("--overlap", type=int, default=20, help="overlapping words")
    args = parser.parse_args()

    documents = load_documents(args.data)
    passages = [
        passage
        for document in documents
        for passage in chunk_document(document, args.chunk_size, args.overlap)
    ]
    results = rank_passages(args.query, passages, args.top_k)
    if not results:
        print("No matching evidence found.")
        return

    print("Retrieved evidence (not a generated answer):\n")
    for passage, score in results:
        print(f"[{passage.passage_id}] score={score:.3f} — {passage.title}")
        print(passage.text)
        print()
    print("Context preview:\n")
    print(assemble_context(results))


if __name__ == "__main__":
    main()
