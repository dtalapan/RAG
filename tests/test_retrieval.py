from typing import Any
from src.evaluation import overlap_ratio, recall_at_multiple_k
from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults
)
from src.retrieval import bm25_search


def _tiny_index() -> dict[str, Any]:
    return {
        "version": 1,
        "max_chunk_size": 2000,
        "n_docs": 3,
        "avg_doc_length": 10.0,
        "chunks": [
            {
                "file_path": "a.py",
                "first_character_index": 0,
                "last_character_index": 12,
                "text": "lora adapter",
            },
            {
                "file_path": "b.py",
                "first_character_index": 0,
                "last_character_index": 14,
                "text": "server endpoint",
            },
            {
                "file_path": "c.py",
                "first_character_index": 0,
                "last_character_index": 15,
                "text": "lora lora lora",
            },
        ],
        "doc_lengths": [2, 2, 3],
        "inverted_index": {
            "lora": [[0, 1], [2, 3]],
            "adapter": [[0, 1]],
            "server": [[1, 1]],
            "endpoint": [[1, 1]],
        },
    }


def test_bm25_ranks_by_idf_and_coverage() -> None:
    results = bm25_search(_tiny_index(), "lora adapter", 2)
    assert len(results) == 2
    assert results[0].source.file_path == "a.py"
    assert results[0].score > results[1].score


def test_bm25_handles_missing_terms() -> None:
    assert bm25_search(_tiny_index(), "nonexistent", 5) == []
    assert bm25_search(_tiny_index(), "", 5) == []
    assert bm25_search(_tiny_index(), "lora", 0) == []


def test_overlap_ratio() -> None:
    assert overlap_ratio(0, 100, 50, 150) == 50 / 150
    assert overlap_ratio(0, 100, 200, 300) == 0.0
    assert overlap_ratio(0, 1000, 100, 200) == 100 / 1000
    assert overlap_ratio(0, 100, 0, 100) == 1.0


def test_recall_at_multiple_k_positive_and_negative() -> None:
    truth = [
        AnsweredQuestion(
            question_id="q1",
            question="?",
            answer="!",
            sources=[
                MinimalSource(
                    file_path="a.py",
                    first_character_index=0,
                    last_character_index=100,
                )
            ],
        )
    ]
    perfect = StudentSearchResults(
        k=5,
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="?",
                retrieved_sources=[
                    MinimalSource(
                        file_path="a.py",
                        first_character_index=0,
                        last_character_index=100,
                    )
                ],
            )
        ],
    )
    assert recall_at_multiple_k(perfect, truth, [1])[1] == 1.0
    miss = StudentSearchResults(
        k=5,
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="?",
                retrieved_sources=[
                    MinimalSource(
                        file_path="z.py",
                        first_character_index=0,
                        last_character_index=100,
                    )
                ],
            )
        ],
    )
    assert recall_at_multiple_k(miss, truth, [1])[1] == 0.0
