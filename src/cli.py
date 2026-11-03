import sys


def _not_ready(command: str) -> None:
    print(f"error: '{command}' is not implemented yet", file=sys.stderr)
    sys.exit(1)


class RagCLI:
    def index(
        self,
        max_chunk_size: int = 2000,
        raw_dir: str = "data/raw",
        save_dir: str = "data/processed"
    ) -> None:
        _not_ready("index")

    def search(self, query: str, k: int = 10) -> None:
        _not_ready("search")

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "data/output/search_results"
    ) -> None:
        _not_ready("search_dataset")

    def answer(self, query: str, k: int = 10) -> None:
        _not_ready("answer")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer"
    ) -> None:
        _not_ready("answer_dataset")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str
    ) -> None:
        _not_ready("evaluate")
