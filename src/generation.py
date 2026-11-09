"""Answer generation using Qwen/Qwen3-0.6B."""

from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path
from typing import cast
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)
from src.models import MinimalSource

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 256
MAX_SOURCE_CHARS = 1200


@lru_cache(maxsize=1)
def _load_model() -> tuple[PreTrainedTokenizerBase, torch.nn.Module]:
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()
    return tokenizer, model


@lru_cache(maxsize=128)
def _read_file(path_str: str) -> str:
    try:
        return Path(path_str).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _source_text(source: MinimalSource) -> str:
    text = _read_file(source.file_path)
    start = max(0, source.first_character_index)
    end = min(len(text), source.last_character_index)
    if end <= start:
        return ""
    return text[start:end]


def build_prompt(question: str, sources: list[MinimalSource]) -> str:
    blocks: list[str] = []
    for i, src in enumerate(sources, 1):
        text = _source_text(src).strip()[:MAX_SOURCE_CHARS]
        if not text:
            continue
        blocks.append(
            f"[{i}] {src.file_path} "
            f"(chars {src.first_character_index}-{src.last_character_index})\n"
            f"{text}"
        )
    if not blocks:
        return (
            "No source excerpts were retrieved for this question.\n\n"
            f"Question: {question}"
        )
    context = "\n\n".join(blocks)
    return (
        "You are a precise assistant. Answer the question using ONLY the "
        "provided source excerpts from the vLLM codebase. If the excerpts "
        "do not contain enough information, say so briefly. Keep the answer "
        "concise and grounded.\n\n"
        f"Source excerpts:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def answer_question(
    question: str,
    sources: list[MinimalSource],
    cache_path: Path | None = None,
) -> str:
    """Generate a grounded answer, using the cache when provided."""
    if not sources:
        return "I don't have enough information to answer this question."
    prompt = build_prompt(question, sources)
    if cache_path is not None:
        from src.caching import get_cached_answer

        cached = get_cached_answer(cache_path, prompt)
        if cached:
            return cached
    try:
        tokenizer, model = _load_model()
    except Exception as exc:
        raise RuntimeError(f"failed to load {MODEL_NAME}: {exc}") from exc
    messages = [{"role": "user", "content": prompt}]
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][inputs["input_ids"].shape[-1]:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
    answer = cast(str, decoded).strip()
    if not answer:
        answer = "I don't have enough information to answer this question."
    if cache_path is not None:
        from src.caching import set_cached_answer
        set_cached_answer(cache_path, prompt, answer)
    return answer
