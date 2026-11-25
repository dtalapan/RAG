"""Command-Line Interface for the RAG pipeline (Python Fire)."""

from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import cast
from tqdm import tqdm
from src.evaluation import recall_at_multiple_k
from src.generation import answer_question
from src.indexing import (
    build_index,
    build_index_incremental,
    load_index,
)
from src.io_utils import (
    load_dataset,
    load_search_results,
    save_search_results,
    save_search_results_and_answer,
)
from src.models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.retrieval import ScoredChunk, bm25_search
from src.caching import (
    CACHE_DB_FILENAME,
    get_cached_results,
    index_fingerprint,
    set_cached_results,
)
from src.http_api import serve as serve_impl


def _die(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def _search_with_cache(
    query: str,
    k: int,
    index: dict[str, object],
    cache_path: Path | None,
    fp: str,
    use_cache: bool,
) -> list[ScoredChunk]:
    """Single source of truth for search + optional caching."""
    if use_cache and cache_path is not None:
        cached = get_cached_results(cache_path, fp, query, k)
        if cached is not None:
            return cached
    results = bm25_search(index, query, k)
    if use_cache and cache_path is not None:
        set_cached_results(cache_path, fp, query, k, results)
    return results


class RagCLI:
    def index(
        self,
        max_chunk_size: int = 1000,
        raw_dir: str = "data/raw",
        save_dir: str = "data/processed",
        incremental: bool = False,
    ) -> None:
        """Ingest raw_dir and build (or incrementally update) the index."""
        try:
            if incremental:
                index = build_index_incremental(
                    Path(raw_dir), Path(save_dir), max_chunk_size
                )
            else:
                index = build_index(
                    Path(raw_dir), Path(save_dir), max_chunk_size
                )
        except Exception as exc:  # noqa: BLE001 - CLI boundary
            _die(f"index failed: {exc}")
            return
        print(
            f"Ingestion complete! Indexed {index['n_docs']} chunks "
            f"under {save_dir}"
        )

    def search(self, query: str, k: int = 10, no_cache: bool = False) -> None:
        """Return the top-k sources for a single query (JSON on stdout)."""
        index_path = Path("data/processed")
        try:
            index = load_index(index_path)
        except Exception as exc:
            _die(f"search failed: {exc}")
            return
        cache_path = None if no_cache else index_path / CACHE_DB_FILENAME
        fp = index_fingerprint(index_path)
        results = _search_with_cache(
            query, k, index, cache_path, fp, use_cache=not no_cache
        )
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
        no_cache: bool = False,
    ) -> None:
        """Run search over a whole dataset and save JSON."""
        index_path = Path("data/processed")
        try:
            index = load_index(index_path)
            dataset = load_dataset(Path(dataset_path))
        except Exception as exc:
            _die(f"search_dataset failed: {exc}")
            return
        cache_path = None if no_cache else index_path / CACHE_DB_FILENAME
        fp = index_fingerprint(index_path)

        per_question: list[MinimalSearchResults] = []
        for q in tqdm(dataset.rag_questions, desc="Searching", unit="q"):
            results = _search_with_cache(
                q.question, k, index, cache_path, fp, use_cache=not no_cache
            )
            per_question.append(
                MinimalSearchResults(
                    question_id=q.question_id,
                    question=q.question,
                    retrieved_sources=[r.source for r in results],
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

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Report recall@k against a ground-truth dataset."""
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

    def serve(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        index_path: str = "data/processed",
    ) -> None:
        try:
            serve_impl(host=host, port=port, index_path=Path(index_path))
        except KeyboardInterrupt:
            pass
        except Exception as exc:
            _die(f"serve failed: {exc}")

    def answer(self, query: str, k: int = 10, no_cache: bool = False) -> None:
        index_path = Path("data/processed")
        try:
            index = load_index(index_path)
        except Exception as exc:
            _die(f"answer failed: {exc}")
            return
        cache_path = None if no_cache else index_path / CACHE_DB_FILENAME
        fp = index_fingerprint(index_path)
        results = _search_with_cache(
            query, k, index, cache_path, fp, use_cache=not no_cache
        )
        sources = [r.source for r in results]
        try:
            text = answer_question(query, sources, cache_path=cache_path)
        except Exception as exc:  # noqa: BLE001 - CLI boundary
            _die(f"generation failed: {exc}")
            return
        payload = {
            "query": query,
            "k": k,
            "answer": text,
            "retrieved_sources": [s.model_dump() for s in sources],
        }
        print(json.dumps(payload, indent=2))

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
        max_questions: int = 0,
        no_cache: bool = False,
    ) -> None:
        """Generate answers for a dataset of search results."""
        try:
            search_results = load_search_results(
                Path(student_search_results_path)
            )
        except Exception as exc:
            _die(f"answer_dataset failed: {exc}")
            return
        cache_path = (
            None
            if no_cache
            else Path("data/processed") / CACHE_DB_FILENAME
        )
        entries = search_results.search_results
        if max_questions > 0:
            entries = entries[:max_questions]
        per_question: list[MinimalAnswer] = []
        for r in tqdm(entries, desc="Answering", unit="q"):
            try:
                text = answer_question(
                    r.question, r.retrieved_sources, cache_path=cache_path
                )
            except Exception as exc:
                text = f"error generating answer: {exc}"
            per_question.append(
                MinimalAnswer(
                    question_id=r.question_id,
                    question=r.question,
                    retrieved_sources=r.retrieved_sources,
                    answer=text,
                )
            )
        out = StudentSearchResultsAndAnswer(
            search_results=per_question, k=search_results.k
        )
        out_path = (
            Path(save_directory) / Path(student_search_results_path).name
        )
        try:
            save_search_results_and_answer(out_path, out)
        except Exception as exc:
            _die(f"save failed: {exc}")
            return
        print(f"Saved student_search_results_and_answer to {out_path}")
