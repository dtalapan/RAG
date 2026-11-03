"""Recall@k with IoU-based span matching, mirroring the moulinette."""

from __future__ import annotations
from src.models import AnsweredQuestion, StudentSearchResults

IOU_THRESHOLD = 0.05


def overlap_ratio(a0: int, a1: int, b0: int, b1: int) -> float:
    inter = max(0, min(a1, b1) - max(a0, b0))
    union = (a1 - a0) + (b1 - b0) - inter
    return inter / union if union > 0 else 0.0


def recall_at_multiple_k(
    student: StudentSearchResults,
    ground_truth: list[AnsweredQuestion],
    ks: list[int],
) -> dict[int, float]:
    student_by_id = {r.question_id: r for r in student.search_results}
    recalls: dict[int, float] = {}
    for k in ks:
        hits: list[float] = []
        for q in ground_truth:
            if not q.sources:
                continue
            result = student_by_id.get(q.question_id)
            retrieved = result.retrieved_sources[:k] if result else []
            found = 0
            for ref in q.sources:
                for cand in retrieved:
                    if cand.file_path != ref.file_path:
                        continue
                    if (
                        overlap_ratio(
                            cand.first_character_index,
                            cand.last_character_index,
                            ref.first_character_index,
                            ref.last_character_index,
                        )
                        >= IOU_THRESHOLD
                    ):
                        found += 1
                        break
            hits.append(found / len(q.sources))
        recalls[k] = sum(hits) / len(hits) if hits else 0.0
    return recalls
