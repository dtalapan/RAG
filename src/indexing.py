"""Build and persist the BM25 index.

Index layout (gzipped JSON under data/processed/bm25_index.json.gz):
{
  "version": 1,
  "max_chunk_size": 1000,
  "n_docs": <int>,
  "avg_doc_length": <float>,
  "chunks": [ {file_path, first_character_index, last_character_index, text} ],
  "doc_lengths": [<int>, ...],
  "inverted_index": { term: [[doc_id, tf], ...] }
}

Manifest layout (gzipped JSON under data/processed/manifest.json.gz):
{
  "version": 1,
  "index_version": 1,
  "max_chunk_size": 1000,
  "files": {
    "<path>": {
      "mtime_ns": <int>,
      "size": <int>,
      "chunks": [
        {first_character_index, last_character_index, text, n_tokens, tokens}
      ]
    }
  }
}

`index --incremental` reads the manifest and re-chunks only files whose
(mtime_ns, size) changed since the last build. The per-chunk token cache
in the manifest means unchanged files skip both chunking and tokenization.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any, Iterator

from tqdm import tqdm

from src.caching import load_pickle_index, save_pickle_index
from src.chunking import DEFAULT_MAX_CHUNK_SIZE, chunk_file
from src.embeddings import EMBEDDINGS_FILENAME, build_embeddings
from src.tokenization import tokenize

INDEX_FILENAME = "bm25_index.json.gz"
INDEX_VERSION = 1
MANIFEST_FILENAME = "manifest.json.gz"
MANIFEST_VERSION = 1

_EXCLUDED_TOP_LEVEL = frozenset({
    "tests", "examples", "benchmarks", "tools",
    ".github", ".buildkite", ".gemini", ".vscode",
    "docker", "requirements", "csrc", ".git",
})


def build_index(
    raw_dir: Path,
    save_dir: Path,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
    with_embeddings: bool = False,
) -> dict[str, Any]:
    """Walk raw_dir, chunk every text file, build index + manifest."""
    save_dir.mkdir(parents=True, exist_ok=True)
    files_manifest: dict[str, dict[str, Any]] = {}
    for path in tqdm(_iter_files(raw_dir), desc="Chunking", unit="file"):
        label = str(path)
        try:
            st = path.stat()
        except OSError:
            continue
        files_manifest[label] = {
            "mtime_ns": st.st_mtime_ns,
            "size": st.st_size,
            "chunks": _process_file(path, label, max_chunk_size),
        }
    index = _finalize(files_manifest, save_dir, max_chunk_size)
    if with_embeddings:
        _build_semantic_index(index, save_dir)
    return index


def build_index_incremental(
    raw_dir: Path,
    save_dir: Path,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
) -> dict[str, Any]:
    """Like build_index, but skip re-chunking unchanged files."""
    manifest_path = save_dir / MANIFEST_FILENAME
    old_manifest = _load_manifest(manifest_path)
    if old_manifest is None:
        print(
            "[incremental] no usable manifest - falling back to full build",
            file=sys.stderr,
        )
        return build_index(raw_dir, save_dir, max_chunk_size)
    if old_manifest.get("max_chunk_size") != max_chunk_size:
        print(
            "[incremental] max_chunk_size changed - full rebuild",
            file=sys.stderr,
        )
        return build_index(raw_dir, save_dir, max_chunk_size)

    old_files: dict[str, dict[str, Any]] = old_manifest["files"]
    new_files: dict[str, dict[str, Any]] = {}
    reused = rechunked = added = 0

    for path in tqdm(
        _iter_files(raw_dir), desc="Scanning", unit="file"
    ):
        label = str(path)
        try:
            st = path.stat()
        except OSError:
            continue
        old = old_files.get(label)
        if (
            old is not None
            and old.get("mtime_ns") == st.st_mtime_ns
            and old.get("size") == st.st_size
        ):
            new_files[label] = old
            reused += 1
        else:
            if old is None:
                added += 1
            else:
                rechunked += 1
            new_files[label] = {
                "mtime_ns": st.st_mtime_ns,
                "size": st.st_size,
                "chunks": _process_file(path, label, max_chunk_size),
            }

    deleted = len(set(old_files) - set(new_files))
    print(
        f"[incremental] reused={reused} rechunked={rechunked} "
        f"added={added} deleted={deleted}",
        file=sys.stderr,
    )
    return _finalize(new_files, save_dir, max_chunk_size)


def load_index(save_dir: Path) -> dict[str, Any]:
    """Load a persisted index, preferring the fast pickle cache."""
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


# ---------- internals -------------------------------------------------------

def _process_file(
    path: Path, label: str, max_chunk_size: int
) -> list[dict[str, Any]]:
    """Chunk + tokenize one file. Returns manifest-ready chunk dicts."""
    result: list[dict[str, Any]] = []
    for chunk in chunk_file(path, label, max_chunk_size):
        tokens = tokenize(chunk.text)
        tf: dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1
        result.append(
            {
                "first_character_index": chunk.first_character_index,
                "last_character_index": chunk.last_character_index,
                "text": chunk.text,
                "n_tokens": len(tokens),
                "tokens": tf,
            }
        )
    return result


def _finalize(
    files_manifest: dict[str, dict[str, Any]],
    save_dir: Path,
    max_chunk_size: int,
) -> dict[str, Any]:
    """Assemble index from per-file chunks, persist index + manifest."""
    chunks: list[dict[str, Any]] = []
    doc_lengths: list[int] = []
    inverted: dict[str, dict[int, int]] = {}
    for label, entry in files_manifest.items():
        for mc in entry["chunks"]:
            doc_id = len(chunks)
            chunks.append(
                {
                    "file_path": label,
                    "first_character_index": mc["first_character_index"],
                    "last_character_index": mc["last_character_index"],
                    "text": mc["text"],
                }
            )
            doc_lengths.append(mc["n_tokens"])
            for term, count in mc["tokens"].items():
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
                inverted.items(), desc="Persisting", unit="term",
                leave=False,
            )
        },
    }
    _save_gzip_json(save_dir / INDEX_FILENAME, index)
    save_pickle_index(index, save_dir)

    manifest: dict[str, Any] = {
        "version": MANIFEST_VERSION,
        "index_version": INDEX_VERSION,
        "max_chunk_size": max_chunk_size,
        "files": files_manifest,
    }
    _save_gzip_json(save_dir / MANIFEST_FILENAME, manifest)
    return index


def _load_manifest(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("version") != MANIFEST_VERSION:
        return None
    if data.get("index_version") != INDEX_VERSION:
        return None
    if not isinstance(data.get("files"), dict):
        return None
    return data


def _iter_files(root: Path) -> Iterator[Path]:
    """Yield files under root, skipping non-answer directories."""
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


def _build_semantic_index(
    index: dict[str, Any], save_dir: Path
) -> None:
    """Encode all chunks and persist embeddings next to the BM25 index."""
    texts = [c["text"] for c in index["chunks"]]
    if not texts:
        print("[embeddings] no chunks to encode", file=sys.stderr)
        return
    build_embeddings(texts, save_dir / EMBEDDINGS_FILENAME)


def _save_gzip_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    tmp.replace(path)
