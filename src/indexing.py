"""Build and persist the BM25 index.

Index layout (gzipped JSON under data/processed/bm25_index.json.gz):
{
  "version": 1,
  "max_chunk_size": 2000,
  "n_docs": <int>,
  "avg_doc_length": <float>,
  "chunks": [ {file_path, first_character_index, last_character_index, text} ],
  "doc_lengths": [<int>, ...],
  "inverted_index": { term: [[doc_id, tf], ...] }
}
"""

from __future__ import annotations
import gzip
import json
from pathlib import Path
from typing import Any, Iterator
from tqdm import tqdm
from src.caching import load_pickle_index, save_pickle_index
from src.chunking import DEFAULT_MAX_CHUNK_SIZE, chunk_file
from src.tokenization import tokenize

INDEX_FILENAME = "bm25_index.json.gz"
INDEX_VERSION = 1


def build_index(
    raw_dir: Path,
    save_dir: Path,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
) -> dict[str, Any]:
    save_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[dict[str, Any]] = []
    doc_lengths: list[int] = []
    inverted: dict[str, dict[int, int]] = {}
    for path in tqdm(_iter_files(raw_dir), desc="Chunking", unit="file"):
        label = str(path)
        for chunk in chunk_file(path, label, max_chunk_size):
            doc_id = len(chunks)
            chunks.append(
                {
                    "file_path": chunk.file_path,
                    "first_character_index": chunk.first_character_index,
                    "last_character_index": chunk.last_character_index,
                    "text": chunk.text,
                }
            )
            tokens = tokenize(chunk.text)
            doc_lengths.append(len(tokens))
            tf: dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            for term, count in tf.items():
                inverted.setdefault(term, {})[doc_id] = count
    n_docs = len(chunks)
    avgdl = (sum(doc_lengths) / n_docs) if n_docs else 0.0
    index: dict[str, Any] = {
        "version": INDEX_VERSION,
        "max_chunk_size": max_chunk_size,
        "n_docs": n_docs,
        "avg_doc_length": avgdl,
        "chunks": chunks,
        "doc_lengths": doc_lengths,
        "inverted_index": {
            term: sorted(postings.items())
            for term, postings in tqdm(
                inverted.items(), desc="Persisting", unit="term", leave=False
            )
        },
    }
    _save_gzip_json(save_dir / INDEX_FILENAME, index)
    save_pickle_index(index, save_dir)
    return index


def load_index(save_dir: Path) -> dict[str, Any]:
    cached = load_pickle_index(save_dir)
    if cached is not None and cached.get("version") == INDEX_VERSION:
        return cached
    path = save_dir / INDEX_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"index not found: {path}; run `uv run python -m src index` first"
        )
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        index: dict[str, Any] = json.load(fh)
    if index.get("version") != INDEX_VERSION:
        raise ValueError(
            f"index version mismatch at {path}: "
            f"got {index.get('version')}, expected {INDEX_VERSION}; re-index"
        )
    return index


_EXCLUDED_TOP_LEVEL = frozenset({
    "tests", "examples", "benchmarks", "tools",
    ".github", ".buildkite", ".gemini", ".vscode",
    "docker", "requirements", "csrc", ".git",
})


def _iter_files(root: Path) -> Iterator[Path]:
    """Yield files under root, skipping non-answer directories.

    Handles both `data/raw/` and `data/raw/vllm-0.10.1/` as the root by
    checking the first two path components against the excluded set.
    """
    root_resolved = root.resolve()
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        try:
            rel = p.resolve().relative_to(root_resolved)
        except ValueError:
            continue
        parts = rel.parts
        if parts and parts[0] in _EXCLUDED_TOP_LEVEL:
            continue
        if len(parts) > 1 and parts[1] in _EXCLUDED_TOP_LEVEL:
            continue
        yield p


def _save_gzip_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    tmp.replace(path)
