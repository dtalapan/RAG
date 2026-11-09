"""Unit tests for the cache layer (sqlite + pickle + fingerprint)."""

from pathlib import Path

from src.caching import (
    get_cached_answer,
    get_cached_results,
    index_fingerprint,
    load_pickle_index,
    save_pickle_index,
    set_cached_answer,
    set_cached_results,
)
from src.models import MinimalSource
from src.retrieval import ScoredChunk


def test_pickle_roundtrip(tmp_path: Path) -> None:
    payload = {"version": 1, "n_docs": 3, "chunks": []}
    save_pickle_index(payload, tmp_path)
    loaded = load_pickle_index(tmp_path)
    assert loaded == payload


def test_fingerprint_changes_when_file_changes(tmp_path: Path) -> None:
    f = tmp_path / "bm25_index.pkl"
    f.write_bytes(b"x")
    fp1 = index_fingerprint(tmp_path)
    f.write_bytes(b"xx")
    fp2 = index_fingerprint(tmp_path)
    assert fp1 != fp2


def test_query_cache_roundtrip(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.db"
    results = [
        ScoredChunk(
            source=MinimalSource(
                file_path="a.py",
                first_character_index=0,
                last_character_index=10,
            ),
            text="hello",
            score=1.5,
        )
    ]
    assert get_cached_results(cache_path, "fp1", "q", 5) is None
    set_cached_results(cache_path, "fp1", "q", 5, results)
    got = get_cached_results(cache_path, "fp1", "q", 5)
    assert got is not None
    assert len(got) == 1
    assert got[0].source.file_path == "a.py"
    assert get_cached_results(cache_path, "fp2", "q", 5) is None


def test_answer_cache_roundtrip(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.db"
    assert get_cached_answer(cache_path, "the prompt") is None
    set_cached_answer(cache_path, "the prompt", "the answer")
    assert get_cached_answer(cache_path, "the prompt") == "the answer"
    assert get_cached_answer(cache_path, "different prompt") is None
