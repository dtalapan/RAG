"""Command-Line Interface for the RAG pipeline (Python Fire)."""

from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import cast
from tqdm import tqdm
from src.evaluation import recall_at_multiple_k
from src.indexing import build_index, load_index
from src.io_utils import (
    load_dataset,
    load_search_results,
    save_search_results,
)
from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    StudentSearchResults,
)
from src.retrieval import bm25_search


def _die(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


class RagCLI:
    def index(
        self,
        max_chunk_size: int = 1200,
        raw_dir: str = "data/raw",
        save_dir: str = "data/processed",
    ) -> None:
        try:
            index = build_index(Path(raw_dir), Path(save_dir), max_chunk_size)
        except Exception as exc:
            _die(f"index failed: {exc}")
            return
        print(
            f"Ingestion complete! Indexed {index['n_docs']} chunks "
            f"under {save_dir}"
        )

    def search(self, query: str, k: int = 10) -> None:
        try:
            index = load_index(Path("data/processed"))
            results = bm25_search(index, query, k)
        except Exception as exc:
            _die(f"search failed: {exc}")
            return
        payload = {
            "query": query,
            "k": k,
            "retrieved_sources": [r.source.model_dump() for r in results],
        }
        print(json.dumps(payload, indent=2))

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "data/output/search_results",
    ) -> None:
        try:
            index = load_index(Path("data/processed"))
            dataset = load_dataset(Path(dataset_path))
        except Exception as exc:
            _die(f"search_dataset failed: {exc}")
            return
        per_question: list[MinimalSearchResults] = []
        for q in tqdm(dataset.rag_questions, desc="Searching", unit="q"):
            top = bm25_search(index, q.question, k)
            per_question.append(
                MinimalSearchResults(
                    question_id=q.question_id,
                    question=q.question,
                    retrieved_sources=[r.source for r in top],
                )
            )
        out = StudentSearchResults(search_results=per_question, k=k)
        out_path = Path(save_directory) / Path(dataset_path).name
        try:
            save_search_results(out_path, out)
        except Exception as exc:
            _die(f"save failed: {exc}")
            return
        print(f"Saved student_search_results to {out_path}")

    def answer(self, query: str, k: int = 10) -> None:
        _die("'answer' is not implemented yet")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
    ) -> None:
        _die("'answer_dataset' is not implemented yet")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        try:
            student = load_search_results(Path(student_search_results_path))
            truth = load_dataset(Path(dataset_path))
        except Exception as exc:
            _die(f"evaluate failed: {exc}")
            return
        answered: list[AnsweredQuestion] = [
            cast(AnsweredQuestion, q)
            for q in truth.rag_questions
            if getattr(q, "sources", None)
        ]
        if not answered:
            _die("no answered questions in dataset_path")
            return
        ks = sorted({1, 3, 5, 10, student.k})
        metrics = recall_at_multiple_k(student, answered, ks)
        print(f"Questions evaluated: {len(answered)}")
        for k in ks:
            r = metrics[k]
            print(f"Recall@{k}: {r:.3f} ({r * 100:.1f}%)")
