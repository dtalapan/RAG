"""Tokenizer tuned for code: handles identifiers, keeps both forms."""

from __future__ import annotations
import re

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*|[0-9]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_MIN_LEN = 2


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for match in _WORD_RE.finditer(text):
        raw = match.group(0)
        lower = raw.lower()
        if len(lower) >= _MIN_LEN:
            out.append(lower)
        for sub in _CAMEL_RE.findall(raw):
            sub_lower = sub.lower()
            if len(sub_lower) >= _MIN_LEN and sub_lower != lower:
                out.append(sub_lower)
    return out
