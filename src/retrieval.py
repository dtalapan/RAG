"""BM25 scoring and top-k retrieval over the persisted index."""

from __future__ import annotations
import heapq
import math
from dataclasses import dataclass
from typing import Any
from src.models import MinimalSource
from src.tokenization import tokenize

K1 = 1.5
B = 0.75


@dataclass(frozen=True)
class ScoredChunk:
    source: MinimalSource
    text: str
    score: float


def bm25_search(
    index: dict[str, Any], query: str, k: int
) -> list[ScoredChunk]:
    if k <= 0 or not query or not query.strip():
        return []
    terms = set(tokenize(query))
    if not terms:
        return []
    inverted: dict[str, list[list[int]]] = index["inverted_index"]
    n_docs: int = index["n_docs"]
    avgdl: float = index["avg_doc_length"]
    doc_lengths: list[int] = index["doc_lengths"]
    chunks: list[dict[str, Any]] = index["chunks"]
    if n_docs == 0 or avgdl <= 0:
        return []
    scores: dict[int, float] = {}
    for term in terms:
        postings = inverted.get(term)
        if not postings:
            continue
        df = len(postings)
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        for pair in postings:
            doc_id, tf = pair[0], pair[1]
            dl = doc_lengths[doc_id]
            denom = tf + K1 * (1.0 - B + B * dl / avgdl)
            scores[doc_id] = scores.get(doc_id, 0.0) + idf * (tf * (K1 + 1.0)) / denom
    if not scores:
        return []
    top = heapq.nlargest(k, scores.items(), key=lambda item: item[1])
    return [
        ScoredChunk(
            source=MinimalSource(
                file_path=chunks[doc_id]["file_path"],
                first_character_index=chunks[doc_id]["first_character_index"],
                last_character_index=chunks[doc_id]["last_character_index"],
            ),
            text=chunks[doc_id]["text"],
            score=score,
        )
        for doc_id, score in top
    ]
