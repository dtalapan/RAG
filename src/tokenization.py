# """Tokenizer tuned for code: identifiers, camelCase, stopword filtering."""

# from __future__ import annotations
# import re

# _WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*|[0-9]+")
# _CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
# _MIN_LEN = 2
# _STOPWORDS = frozenset({
#     "a", "an", "and", "as", "at", "but", "by", "for", "from", "in",
#     "into", "of", "on", "or", "than", "then", "to", "with",
#     "are", "be", "been", "being", "can", "could", "did", "do", "does",
#     "doing", "had", "has", "have", "having", "he", "her", "here",
#     "hers", "him", "his", "how", "i", "if", "is", "it", "its", "me",
#     "might", "must", "my", "shall", "she", "should", "so", "such",
#     "that", "the", "their", "theirs", "them", "there", "these", "they",
#     "this", "those", "too", "us", "was", "we", "were", "what", "when",
#     "where", "which", "while", "who", "whom", "whose", "why", "will",
#     "would", "you", "your", "yours",
#     "def", "class", "return", "self", "cls",
# })


# def tokenize(text: str) -> list[str]:
#     out: list[str] = []
#     for match in _WORD_RE.finditer(text):
#         raw = match.group(0)
#         lower = raw.lower()
#         if len(lower) >= _MIN_LEN and lower not in _STOPWORDS:
#             out.append(lower)
#         for sub in _CAMEL_RE.findall(raw):
#             sub_lower = sub.lower()
#             if (
#                 len(sub_lower) >= _MIN_LEN
#                 and sub_lower != lower
#                 and sub_lower not in _STOPWORDS
#             ):
#                 out.append(sub_lower)
#     return out

"""Tokenizer tuned for code: identifiers, camelCase, stopword filtering."""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*|[0-9]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_MIN_LEN = 2

_STOPWORDS = frozenset({
    "a", "an", "and", "as", "at", "but", "by", "for", "from", "in",
    "into", "of", "on", "or", "than", "then", "to", "with",
    "are", "be", "been", "being", "can", "could", "did", "do", "does",
    "doing", "had", "has", "have", "having", "he", "her", "here",
    "hers", "him", "his", "how", "i", "if", "is", "it", "its", "me",
    "might", "must", "my", "shall", "she", "should", "so", "such",
    "that", "the", "their", "theirs", "them", "there", "these", "they",
    "this", "those", "too", "us", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "whose", "why", "will",
    "would", "you", "your", "yours",
    "def", "class", "return", "self", "cls",
})


def tokenize(text: str) -> list[str]:
    """Split text into lowercase tokens, adding camelCase subtokens."""
    out: list[str] = []
    for match in _WORD_RE.finditer(text):
        raw = match.group(0)
        lower = raw.lower()
        if len(lower) >= _MIN_LEN and lower not in _STOPWORDS:
            out.append(lower)
        for sub in _CAMEL_RE.findall(raw):
            sub_lower = sub.lower()
            if (
                len(sub_lower) >= _MIN_LEN
                and sub_lower != lower
                and sub_lower not in _STOPWORDS
            ):
                out.append(sub_lower)
    return out
