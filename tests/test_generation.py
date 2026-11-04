"""Unit tests for prompt building (no model load)."""

from pathlib import Path
from src.generation import build_prompt
from src.models import MinimalSource


def test_prompt_includes_question_and_excerpts(tmp_path: Path) -> None:
    src_file = tmp_path / "sample.py"
    body = "def answer_function():\n    return 42\n"
    src_file.write_text(body, encoding="utf-8")
    src = MinimalSource(
        file_path=str(src_file),
        first_character_index=0,
        last_character_index=len(body),
    )
    prompt = build_prompt("What does answer_function return?", [src])
    assert "What does answer_function return?" in prompt
    assert "answer_function" in prompt
    assert "return 42" in prompt


def test_prompt_handles_empty_sources() -> None:
    prompt = build_prompt("anything?", [])
    assert "anything?" in prompt


def test_prompt_skips_missing_files() -> None:
    src = MinimalSource(
        file_path="/nonexistent/does/not/exist.py",
        first_character_index=0,
        last_character_index=100,
    )
    prompt = build_prompt("test?", [src])
    assert "test?" in prompt
    assert "(chars" not in prompt
