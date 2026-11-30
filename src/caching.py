"""Persistent chaches: fast index load (pickle) and query/answer caching (sqlite)"""

from __future__ import annotations
import hashlib
import json
import pickle
import sqlite3
from pathlib import Path
from typing import Any
from src.models import MinimalSource
from src.retrieval import ScoredChunk

PICKLE_INDEX_FILENAME = "bm25_index.pkl"
GZIP_INDEX_FILENAME = "bm25_index.json_gz"
CACHE_DB_FILENAME = "cache.db"


def save_pickle_index(index: dict[str, Any], save_dir: Path) -> None:
    path = save_dir / PICKLE_INDEX_FILENAME
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(index, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def load_pickle_index(save_dir: Path) -> dict[str, Any] | None:
    path = save_dir / PICKLE_INDEX_FILENAME
    if not path.exists():
        return None
    try:
        with path.open("rb") as fh:
            loaded = pickle.load(fh)
    except (
        pickle.UnpicklingError,
        EOFError,
        OSError,
        AttributeError
    ):
        return None
    if not isinstance(loaded, dict):
        return None
    return loaded


def index_fingerprint(save_dir: Path) -> str:
    """Stable string that changes when index or embeddings are rebuilt."""
    parts: list[str] = []
    for name in (
        PICKLE_INDEX_FILENAME,
        GZIP_INDEX_FILENAME,
        "embeddings.pt",
    ):
        path = save_dir / name
        if path.exists():
            st = path.stat()
            parts.append(f"{name}:{st.st_mtime_ns}:{st.st_size}")
    return "|".join(parts) if parts else "none"


def _connect(cache_path: Path) -> sqlite3.Connection:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(cache_path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS query_cache ("
        "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS answer_cache ("
        "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    return conn


def _query_key(
    index_fp: str, query: str, k: int, mode: str = "bm25"
) -> str:
    h = hashlib.sha256()
    h.update(index_fp.encode())
    h.update(b"\0")
    h.update(mode.encode())
    h.update(b"\0")
    h.update(query.encode())
    h.update(b"\0")
    h.update(str(k).encode())
    return h.hexdigest()


def _answer_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def get_cached_results(
    cache_path: Path,
    index_fp: str,
    query: str,
    k: int,
    mode: str = "bm25",
) -> list[ScoredChunk] | None:
    """Return cached top-k results or None."""
    if not cache_path.exists():
        return None
    try:
        with _connect(cache_path) as conn:
            row = conn.execute(
                "SELECT value FROM query_cache WHERE key = ?",
                (_query_key(index_fp, query, k, mode),),
            ).fetchone()
    except sqlite3.Error:
        return None
    if not row:
        return None
    try:
        payload = json.loads(row[0])
        return [
            ScoredChunk(
                source=MinimalSource(**item["source"]),
                text=item["text"],
                score=item["score"],
            )
            for item in payload
        ]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def set_cached_results(
    cache_path: Path,
    index_fp: str,
    query: str,
    k: int,
    results: list[ScoredChunk],
    mode: str = "bm25",
) -> None:
    """Persist top-k results. Best effort; failures are silently ignored."""
    payload = [
        {"source": r.source.model_dump(), "text": r.text, "score": r.score}
        for r in results
    ]
    try:
        with _connect(cache_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO query_cache (key, value) VALUES (?, ?)",
                (_query_key(index_fp, query, k, mode), json.dumps(payload)),
            )
    except sqlite3.Error:
        pass


def get_cached_answer(cache_path: Path, prompt: str) -> str | None:
    """Return cached generated answer or None."""
    if not cache_path.exists():
        return None
    try:
        with _connect(cache_path) as conn:
            row = conn.execute(
                "SELECT value FROM answer_cache WHERE key = ?",
                (_answer_key(prompt),),
            ).fetchone()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def set_cached_answer(cache_path: Path, prompt: str, answer: str) -> None:
    """Persist generated answer. Best effort."""
    try:
        with _connect(cache_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO answer_cache (key, value) VALUES (?, ?)",
                (_answer_key(prompt), answer),
            )
    except sqlite3.Error:
        pass
