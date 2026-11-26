"""Semantic embeddings built with a small CPU model (all-MiniLM-L6-v2)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDINGS_FILENAME = "embeddings.pt"
EMBEDDINGS_VERSION = 1
EMBED_BATCH_SIZE = 64
MAX_SEQ_LEN = 128


@lru_cache(maxsize=1)
def _load_model() -> tuple[PreTrainedTokenizerBase, torch.nn.Module]:
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, dtype=torch.float32)
    model.eval()  # type: ignore[no-untyped-call]
    return tokenizer, model


def encode_texts(texts: list[str]) -> torch.Tensor:
    """Encode texts to L2-normalized embeddings. Shape [N, 384]."""
    if not texts:
        return torch.zeros((0, 384), dtype=torch.float32)
    tokenizer, model = _load_model()
    chunks: list[torch.Tensor] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN,
            return_tensors="pt",
        )
        with torch.no_grad():
            outputs = model(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        summed = (outputs.last_hidden_state * mask).sum(1)
        counts = mask.sum(1).clamp(min=1e-9)
        emb = summed / counts
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        chunks.append(emb)
    return torch.cat(chunks, dim=0)


def build_embeddings(chunk_texts: list[str], save_path: Path) -> torch.Tensor:
    """Encode every chunk and persist the tensor to disk."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[embeddings] encoding {len(chunk_texts)} chunks...", flush=True)
    embeddings = encode_texts(chunk_texts)
    payload: dict[str, Any] = {
        "version": EMBEDDINGS_VERSION,
        "model_name": MODEL_NAME,
        "dim": int(embeddings.shape[1]) if embeddings.numel() else 384,
        "n_docs": int(embeddings.shape[0]),
        "embeddings": embeddings,
    }
    tmp = save_path.with_suffix(save_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(save_path)
    size_mb = save_path.stat().st_size // (1024 * 1024)
    print(f"[embeddings] saved {save_path} ({size_mb} MB)", flush=True)
    return embeddings


def load_embeddings(save_path: Path) -> torch.Tensor | None:
    """Load persisted embeddings, or None if missing, stale, or corrupt."""
    if not save_path.exists():
        return None
    try:
        payload = torch.load(
            save_path, map_location="cpu", weights_only=False
        )
    except (OSError, RuntimeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("version") != EMBEDDINGS_VERSION:
        return None
    emb = payload.get("embeddings")
    if not isinstance(emb, torch.Tensor):
        return None
    return emb
