"""Exact cosine k-nearest-neighbour search over normalised vectors."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def cosine_scores(matrix: np.ndarray, query_vector: np.ndarray) -> np.ndarray:
    """Cosine similarity of one query against every row of a normalised matrix."""
    return matrix @ query_vector


def exact_knn(
    matrix: np.ndarray,
    ids: Sequence[str],
    query_vector: np.ndarray,
    k: int,
) -> List[Tuple[str, float]]:
    """Return the best ``k`` distinct passages as ``(id, cosine score)``, ranked."""
    if k <= 0:
        raise ValueError("k must be positive")
    if matrix.shape[0] == 0:
        return []
    scores = cosine_scores(matrix, query_vector)
    order = np.argsort(-scores, kind="stable")
    results: List[Tuple[str, float]] = []
    seen = set()
    for row in order:
        item_id = ids[int(row)]
        if item_id in seen:
            continue
        seen.add(item_id)
        results.append((item_id, float(scores[int(row)])))
        if len(results) == k:
            break
    return results
