"""Tests for incremental indexing (manifest + skip-unchanged logic)."""

import gzip
import json
from pathlib import Path

from src.indexing import (
    MANIFEST_FILENAME,
    build_index,
    build_index_incremental,
)


def _make_corpus(root: Path) -> None:
    (root / "a.py").write_text("def foo():\n    return 1\n")
    (root / "b.md").write_text("# Hello\n\nWorld.\n")
    (root / "c.py").write_text("x = 1\n")


def test_full_index_creates_manifest(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    _make_corpus(raw)
    save = tmp_path / "proc"
    build_index(raw, save, 1000)
    assert (save / MANIFEST_FILENAME).exists()
    with gzip.open(save / MANIFEST_FILENAME, "rt") as fh:
        manifest = json.load(fh)
    assert len(manifest["files"]) == 3


def test_incremental_reuses_unchanged(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    _make_corpus(raw)
    save = tmp_path / "proc"
    build_index(raw, save, 1000)

    with gzip.open(save / MANIFEST_FILENAME, "rt") as fh:
        before = json.load(fh)["files"]

    build_index_incremental(raw, save, 1000)

    with gzip.open(save / MANIFEST_FILENAME, "rt") as fh:
        after = json.load(fh)["files"]

    assert set(before) == set(after)
    for path in before:
        assert before[path]["mtime_ns"] == after[path]["mtime_ns"]
        assert before[path]["size"] == after[path]["size"]


def test_incremental_rechunks_only_changed(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    _make_corpus(raw)
    save = tmp_path / "proc"
    build_index(raw, save, 1000)

    with gzip.open(save / MANIFEST_FILENAME, "rt") as fh:
        before = json.load(fh)["files"]

    (raw / "a.py").write_text("def foo():\n    return 42\n")
    build_index_incremental(raw, save, 1000)

    with gzip.open(save / MANIFEST_FILENAME, "rt") as fh:
        after = json.load(fh)["files"]

    for unchanged in ("b.md", "c.py"):
        key = str(raw / unchanged)
        assert before[key]["mtime_ns"] == after[key]["mtime_ns"]
        assert before[key]["size"] == after[key]["size"]

    key = str(raw / "a.py")
    assert before[key]["size"] != after[key]["size"]


def test_incremental_fallback_when_no_manifest(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    _make_corpus(raw)
    save = tmp_path / "proc"
    index = build_index_incremental(raw, save, 1000)
    assert index["n_docs"] > 0
    assert (save / MANIFEST_FILENAME).exists()


def test_incremental_fallback_on_chunk_size_change(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    _make_corpus(raw)
    save = tmp_path / "proc"
    build_index(raw, save, 1000)
    index = build_index_incremental(raw, save, 500)
    assert index["max_chunk_size"] == 500


def test_incremental_handles_deleted_file(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    _make_corpus(raw)
    save = tmp_path / "proc"
    build_index(raw, save, 1000)

    with gzip.open(save / MANIFEST_FILENAME, "rt") as fh:
        before_n = len(json.load(fh)["files"])

    (raw / "c.py").unlink()
    build_index_incremental(raw, save, 1000)

    with gzip.open(save / MANIFEST_FILENAME, "rt") as fh:
        after_n = len(json.load(fh)["files"])
    assert after_n == before_n - 1
