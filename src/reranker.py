"""Cross-encoder reranker for hybrid retrieval."""

from __future__ import annotations

import os
from functools import lru_cache

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_SEQ_LEN = 512
SCORE_BATCH_SIZE = 16


@lru_cache(maxsize=1)
def _load_reranker() -> tuple[PreTrainedTokenizerBase, torch.nn.Module]:
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, dtype=torch.float32
    )
    model.eval()  # type: ignore[no-untyped-call]
    return tokenizer, model


def score_pairs(query: str, docs: list[str]) -> list[float]:
    """Return a relevance score per (query, doc) pair."""
    if not docs:
        return []
    tokenizer, model = _load_reranker()
    scores: list[float] = []
    for i in range(0, len(docs), SCORE_BATCH_SIZE):
        batch = docs[i : i + SCORE_BATCH_SIZE]
        pairs = [(query, d) for d in batch]
        inputs = tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**inputs).logits
        scores.extend(logits.squeeze(-1).tolist())
    return scores
