"""Two chunking strategies for the RAG index.

- Python is AST-based, where it splits on top-level statements and recurses into
  function/class bodies when a node exceeds max_chunk_size.
- Text is heading-based for Markdown, paragraph-based for other text,
  with line-based fallback for oversized sections.

Every chunk preserves exact character offsets into the original file,
so retrieval's (file_path, first_idx, last_idx) tuple is byte-exact.
"""

from __future__ import annotations
import ast
import bisect
import re
from dataclasses import dataclass
from pathlib import Path


DEFAULT_MAX_CHUNK_SIZE = 1000
PYTHON_SUFFIXES = frozenset({".py", ".pyi"})
MARKDOWN_SUFFIXES = frozenset({".md", ".markdown", ".mdx", ".rst"})
_HEADING_RE = re.compile(r"^#{1,6}\s+\S", re.MULTILINE)
_PARAGRAPH_RE = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Chunk:
    file_path: str
    first_character_index: int
    last_character_index: int
    text: str


def chunk_file(
    path: Path,
    file_path_label: str,
    max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
) -> list[Chunk]:
    if not _is_text_file(path):
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    if not text.strip():
        return []
    suffix = path.suffix.lower()
    if suffix in PYTHON_SUFFIXES:
        spans = chunk_python(text, max_chunk_size)
    elif suffix in MARKDOWN_SUFFIXES:
        spans = chunk_markdown(text, max_chunk_size)
    else:
        spans = chunk_text(text, max_chunk_size)
    return [
        Chunk(
            file_path=file_path_label,
            first_character_index=start,
            last_character_index=end,
            text=text[start:end],
        )
        for start, end in spans
        if end > start
    ]


def _is_text_file(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            head = fh.read(1024)
    except OSError:
        return False
    return b"\x00" not in head


# ---------- Python side ----------

def chunk_python(text: str, max_chunk_size: int) -> list[tuple[int, int]]:
    if len(text) <= max_chunk_size:
        return [(0, len(text))] if text else []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _split_by_lines(text, 0, len(text), max_chunk_size)

    line_starts = _line_starts(text)
    spans: list[tuple[int, int]] = []
    for node in tree.body:
        node_start, node_end = _node_span(node, line_starts, len(text))
        spans.extend(
            _split_span(node, node_start, node_end, line_starts, text, max_chunk_size)
        )
    return _finalize(spans, text, max_chunk_size)


def _node_span(
    node: ast.AST, line_starts: list[int], text_len: int
) -> tuple[int, int]:

    def source_start(n: ast.AST) -> int:
        lineno = getattr(n, "lineno", None)
        col_offset = getattr(n, "col_offset", None)
        if not isinstance(lineno, int) or not isinstance(col_offset, int):
            raise ValueError("AST node has no source location")
        return line_starts[lineno - 1] + col_offset

    start = source_start(node)
    decorators: list[ast.expr] = getattr(node, "decorator_list", [])
    if decorators:
        start = min(start, source_start(decorators[0]))
    end_lineno = getattr(node, "end_lineno", None)
    end_col = getattr(node, "end_col_offset", None)
    if not isinstance(end_lineno, int) or not isinstance(end_col, int):
        return start, text_len
    return start, line_starts[end_lineno - 1] + end_col


def _split_span(
    node: ast.AST,
    start: int,
    end: int,
    line_starts: list[int],
    text: str,
    max_chunk_size: int,
) -> list[tuple[int, int]]:
    if end - start <= max_chunk_size:
        return [(start, end)]
    child_spans = _child_spans(node, line_starts)
    if child_spans:
        return _greedy_merge(child_spans, line_starts, text, max_chunk_size)
    return _split_by_lines(text, start, end, max_chunk_size)


def _child_spans(
    node: ast.AST, line_starts: list[int]
) -> list[tuple[int, int, ast.AST]]:
    body = getattr(node, "body", None)
    if not isinstance(body, list) or not body:
        return []
    node_start, _ = _node_span(node, line_starts, 10**18)
    spans: list[tuple[int, int, ast.AST]] = []
    for i, child in enumerate(body):
        if not isinstance(child, ast.AST):
            continue
        cs, ce = _node_span(child, line_starts, 10**18)
        if i == 0:
            cs = node_start
        spans.append((cs, ce, child))
    return spans


def _greedy_merge(
    spans: list[tuple[int, int, ast.AST]],
    line_starts: list[int],
    text: str,
    max_chunk_size: int,
) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_end: int | None = None
    for cs, ce, child in spans:
        if ce - cs > max_chunk_size:
            if cur_start is not None and cur_end is not None:
                result.append((cur_start, cur_end))
                cur_start = cur_end = None
            result.extend(_split_span(child, cs, ce, line_starts, text, max_chunk_size))
            continue
        if cur_start is None:
            cur_start, cur_end = cs, ce
        elif ce - cur_start <= max_chunk_size:
            cur_end = ce
        else:
            assert cur_end is not None
            result.append((cur_start, cur_end))
            cur_start, cur_end = cs, ce
    if cur_start is not None and cur_end is not None:
        result.append((cur_start, cur_end))
    return result


# ---------- Markdown side ----------


def chunk_markdown(text: str, max_chunk_size: int) -> list[tuple[int, int]]:
    if len(text) <= max_chunk_size:
        return [(0, len(text))] if text else []
    headings = [m.start() for m in _HEADING_RE.finditer(text)]
    if not headings:
        return _split_by_paragraphs(text, 0, len(text), max_chunk_size)
    boundaries = headings + [len(text)]
    sections = list(zip(boundaries[:-1], boundaries[1:]))
    return _merge_sections(sections, text, max_chunk_size)


# ---------- Plain text side -----------

def chunk_text(text: str, max_chunk_size: int) -> list[tuple[int, int]]:
    if len(text) <= max_chunk_size:
        return [(0, len(text))] if text else []
    return _split_by_paragraphs(text, 0, len(text), max_chunk_size)


def _split_by_paragraphs(
    text: str, start: int, end: int, max_chunk_size: int
) -> list[tuple[int, int]]:
    boundaries = [start]
    for m in _PARAGRAPH_RE.finditer(text, start, end):
        boundaries.append(m.end())
    boundaries.append(end)
    boundaries = sorted(set(boundaries))
    sections = [(s, e) for s, e in zip(boundaries[:-1], boundaries[1:]) if e > s]
    return _merge_sections(sections, text, max_chunk_size)


def _merge_sections(
    sections: list[tuple[int, int]], text: str, max_chunk_size: int
) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_end: int | None = None
    for s, e in sections:
        if e - s > max_chunk_size:
            if cur_start is not None and cur_end is not None:
                result.append((cur_start, cur_end))
                cur_start = cur_end = None
            result.extend(_split_by_lines(text, s, e, max_chunk_size))
            continue
        if cur_start is None:
            cur_start, cur_end = s, e
        elif e - cur_start <= max_chunk_size:
            cur_end = e
        else:
            assert cur_end is not None
            result.append((cur_start, cur_end))
            cur_start, cur_end = s, e
    if cur_start is not None and cur_end is not None:
        result.append((cur_start, cur_end))
    return result


# ---------- Line-based fallback side ----------

def _split_by_lines(
    text: str, start: int, end: int, max_chunk_size: int
) -> list[tuple[int, int]]:
    line_starts = _line_starts(text)
    i = bisect.bisect_left(line_starts, start)
    boundaries = [start]
    while i < len(line_starts) and line_starts[i] < end:
        if line_starts[i] > start:
            boundaries.append(line_starts[i])
        i += 1
    boundaries.append(end)
    boundaries = sorted(set(boundaries))
    result: list[tuple[int, int]] = []
    seg_start = boundaries[0]
    for k in range(1, len(boundaries)):
        b = boundaries[k]
        if b - seg_start > max_chunk_size:
            prev = boundaries[k - 1]
            if prev == seg_start:
                cursor = seg_start
                while b - cursor > max_chunk_size:
                    result.append((cursor, cursor + max_chunk_size))
                    cursor += max_chunk_size
                seg_start = cursor
            else:
                result.append((seg_start, prev))
                seg_start = prev
    if seg_start < end:
        result.append((seg_start, end))
    return result


# ---------- Helpers side -----------

def _line_starts(text: str) -> list[int]:
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    return starts


def _finalize(
    spans: list[tuple[int, int]], text: str, max_chunk_size: int
) -> list[tuple[int, int]]:
    cleaned: list[tuple[int, int]] = []
    for s, e in spans:
        s = max(0, s)
        e = min(len(text), e)
        if e <= s:
            continue
        if e - s > max_chunk_size:
            cleaned.extend(_split_by_lines(text, s, e, max_chunk_size))
        else:
            cleaned.append((s, e))
    return cleaned
