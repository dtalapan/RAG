from pathlib import Path
from src.chunking import (
    chunk_file,
    chunk_markdown,
    chunk_python,
    chunk_text,
)

CORPUS = Path("data/raw/vllm-0.10.1")
FUSED_MOE = CORPUS / "vllm/model_executor/layers/fused_moe/fused_batched_moe.py"
LORA_MD = CORPUS / "docs/features/lora.md"


def test_real_python_file_offsets_and_limit() -> None:
    if not FUSED_MOE.exists():
        return
    text = FUSED_MOE.read_text(encoding="utf-8")
    chunks = chunk_file(
        FUSED_MOE,
        "data/raw/vllm-0.10.1/.../fused_batched_moe.py",
        2000
    )
    assert chunks
    for c in chunks:
        assert 0 <= c.first_character_index < c.last_character_index <= len(text)
        assert c.last_character_index - c.first_character_index <= 2000
        assert c.text == text[c.first_character_index:c.last_character_index]
        assert c.text.strip()


def test_reference_span_is_covered() -> None:
    if not FUSED_MOE.exists():
        return
    chunks = chunk_file(
        FUSED_MOE,
        "data/raw/vllm-0.10.1/.../fused_batched_moe.py",
        2000
    )
    ref_start, ref_end = 28416, 28975
    hits = [
        c for c in chunks
        if min(
            c.last_character_index,
            ref_end
        ) > max(c.first_character_index, ref_start)
    ]
    assert hits, "reference span overlaps no chunk"


def test_markdown_chunking() -> None:
    if not LORA_MD.exists():
        return
    text = LORA_MD.read_text(encoding="utf-8")
    for s, e in chunk_markdown(text, 2000):
        assert 0 <= s < e <= len(text)
        assert e - s <= 2000


def test_huge_paragraph_is_split() -> None:
    text = "a" * 5000
    spans = chunk_text(text, 2000)
    assert spans
    for s, e in spans:
        assert e - s <= 2000
    assert sum(e - s for s, e in spans) == 5000


def test_syntax_error_falls_back_to_lines() -> None:
    text = "def broken(:\n    pass\n" * 200
    for s, e in chunk_python(text, 2000):
        assert e - s <= 2000
