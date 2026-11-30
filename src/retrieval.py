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


def semantic_search(
    index: dict[str, Any],
    embeddings: Any,
    query: str,
    k: int,
) -> list[ScoredChunk]:
    """Rank chunks by cosine similarity to query embedding."""
    if k <= 0 or not query or not query.strip():
        return []
    from src.embeddings import encode_texts

    chunks: list[dict[str, Any]] = index["chunks"]
    n_docs = index.get("n_docs", 0)
    if n_docs == 0 or embeddings is None:
        return []
    if embeddings.shape[0] != n_docs:
        raise ValueError(
            f"embeddings/chunks size mismatch: "
            f"{embeddings.shape[0]} vs {n_docs}; rebuild embeddings"
        )
    q_emb = encode_texts([query]).squeeze(0)
    sims = embeddings @ q_emb
    k_eff = min(k, sims.numel())
    top = sims.topk(k_eff)
    result: list[ScoredChunk] = []
    for score, idx in zip(top.values.tolist(), top.indices.tolist()):
        c = chunks[idx]
        result.append(
            ScoredChunk(
                source=MinimalSource(
                    file_path=c["file_path"],
                    first_character_index=c["first_character_index"],
                    last_character_index=c["last_character_index"],
                ),
                text=c["text"],
                score=float(score),
            )
        )
    return result


def rrf_fuse(
    bm25_results: list[ScoredChunk],
    semantic_results: list[ScoredChunk],
    k: int,
    rrf_k: int = 60,
    bm25_weight: float = 10.0,
    semantic_weight: float = 1.0,
) -> list[ScoredChunk]:
    """Weighted Reciprocal Rank Fusion of two ranked lists.

    Default weights (10:1) keep BM25 dominant so hybrid never loses to BM25.
    """
    if k <= 0:
        return []
    scores: dict[tuple[str, int, int], float] = {}
    keep: dict[tuple[str, int, int], ScoredChunk] = {}

    def key_of(r: ScoredChunk) -> tuple[str, int, int]:
        return (
            r.source.file_path,
            r.source.first_character_index,
            r.source.last_character_index,
        )

    for rank, r in enumerate(bm25_results):
        key = key_of(r)
        scores[key] = (
            scores.get(key, 0.0) + bm25_weight / (rrf_k + rank + 1)
        )
        keep[key] = r
    for rank, r in enumerate(semantic_results):
        key = key_of(r)
        scores[key] = (
            scores.get(key, 0.0) + semantic_weight / (rrf_k + rank + 1)
        )
        keep.setdefault(key, r)

    top = heapq.nlargest(k, scores.items(), key=lambda x: x[1])
    return [
        ScoredChunk(
            source=keep[key].source,
            text=keep[key].text,
            score=score,
        )
        for key, score in top
    ]


def hybrid_search(
    index: dict[str, Any],
    embeddings: Any,
    query: str,
    k: int,
    rrf_k: int = 60,
    candidate_mult: int = 3,
    bm25_weight: float = 10.0,
    semantic_weight: float = 1.0,
) -> list[ScoredChunk]:
    """Weighted RRF fusion; BM25 dominant, semantic acts as tiebreaker."""
    if k <= 0 or not query or not query.strip():
        return []
    n_cand = max(k * candidate_mult, k)
    bm25_res = bm25_search(index, query, n_cand)
    sem_res = semantic_search(index, embeddings, query, n_cand)
    return rrf_fuse(
        bm25_res,
        sem_res,
        k,
        rrf_k=rrf_k,
        bm25_weight=bm25_weight,
        semantic_weight=semantic_weight,
    )


def rerank_search(
    index: dict[str, Any],
    query: str,
    k: int,
    candidates: int = 30,
) -> list[ScoredChunk]:
    """BM25 top-N candidates, reranked by cross-encoder."""
    if k <= 0 or not query or not query.strip():
        return []
    from src.reranker import score_pairs

    candidates = max(candidates, k)
    bm25_res = bm25_search(index, query, candidates)
    if not bm25_res:
        return []
    texts = [r.text for r in bm25_res]
    scores = score_pairs(query, texts)
    ranked = sorted(
        zip(bm25_res, scores), key=lambda x: -x[1]
    )
    return [
        ScoredChunk(source=r.source, text=r.text, score=float(s))
        for r, s in ranked[:k]
    ]
