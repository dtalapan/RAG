"""JSON I/O helpers with pydantic validation and graceful errors."""

from __future__ import annotations
from typing import Any
import json
from pathlib import Path
from pydantic import ValidationError
from src.models import (
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"file not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"not a file: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object at top level in {path}")
    return data


def load_dataset(path: Path) -> RagDataset:
    raw = _read_json(path)
    try:
        return RagDataset.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"dataset schema mismatch in {path}:\n{exc}") from exc


def load_search_results(path: Path) -> StudentSearchResults:
    raw = _read_json(path)
    try:
        return StudentSearchResults.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(
            f"search results schema mismatch in {path}:\n{exc}"
        ) from exc


def save_search_results(path: Path, results: StudentSearchResults) -> None:
    _atomic_write_json(path, results.model_dump())


def save_search_results_and_answer(
    path: Path, results: StudentSearchResultsAndAnswer
) -> None:
    _atomic_write_json(path, results.model_dump())


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    tmp.replace(path)
