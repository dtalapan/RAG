"""Unit tests for embeddings, RRF fusion, and reranker stubs."""

from pathlib import Path

import torch

from src.embeddings import EMBEDDINGS_VERSION, load_embeddings
from src.models import MinimalSource
from src.retrieval import ScoredChunk, rrf_fuse


def _fake_embeddings(n: int = 5, dim: int = 384) -> torch.Tensor:
    emb = torch.randn(n, dim)
    return torch.nn.functional.normalize(emb, p=2, dim=1)


def test_load_embeddings_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "embeddings.pt"
    emb = _fake_embeddings()
    payload = {
        "version": EMBEDDINGS_VERSION,
        "model_name": "test",
        "dim": 384,
        "n_docs": 5,
        "embeddings": emb,
    }
    torch.save(payload, path)
    loaded = load_embeddings(path)
    assert loaded is not None
    assert loaded.shape == (5, 384)
    assert torch.allclose(loaded, emb)


def test_load_embeddings_missing_returns_none(tmp_path: Path) -> None:
    assert load_embeddings(tmp_path / "nope.pt") is None


def test_load_embeddings_version_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "emb.pt"
    payload = {
        "version": 999,
        "model_name": "test",
        "dim": 384,
        "n_docs": 1,
        "embeddings": _fake_embeddings(1),
    }
    torch.save(payload, path)
    assert load_embeddings(path) is None


def _scored(fp: str, a: int, b: int, score: float) -> ScoredChunk:
    return ScoredChunk(
        source=MinimalSource(
            file_path=fp,
            first_character_index=a,
            last_character_index=b,
        ),
        text=f"{fp}:{a}-{b}",
        score=score,
    )


def test_rrf_heavy_bm25_weight_keeps_bm25_top() -> None:
    bm25 = [
        _scored("a.py", 0, 10, 5.0),
        _scored("b.py", 0, 10, 4.0),
    ]
    semantic = [
        _scored("c.py", 0, 10, 0.9),
        _scored("b.py", 0, 10, 0.8),
    ]
    fused = rrf_fuse(bm25, semantic, k=10, bm25_weight=10.0)
    # With 10:1 weighting, BM25's top stays first
    assert fused[0].source.file_path == "a.py"


def test_rrf_equal_weights_prefers_overlap() -> None:
    bm25 = [
        _scored("a.py", 0, 10, 5.0),
        _scored("b.py", 0, 10, 4.0),
    ]
    semantic = [
        _scored("c.py", 0, 10, 0.9),
        _scored("a.py", 0, 10, 0.8),
    ]
    fused = rrf_fuse(bm25, semantic, k=10, bm25_weight=1.0)
    # a.py appears in both lists → should rank first
    assert fused[0].source.file_path == "a.py"


def test_rrf_respects_k() -> None:
    bm25 = [_scored(f"a{i}.py", 0, 10, 1.0) for i in range(10)]
    semantic = [_scored(f"b{i}.py", 0, 10, 1.0) for i in range(10)]
    fused = rrf_fuse(bm25, semantic, k=5)
    assert len(fused) == 5


def test_rrf_empty_inputs() -> None:
    assert rrf_fuse([], [], 10) == []
    out = rrf_fuse([_scored("a.py", 0, 10, 1.0)], [], 10)
    assert out[0].source.file_path == "a.py"
