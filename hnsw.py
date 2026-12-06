"""A simplified Hierarchical Navigable Small World index.

Only the parts the Lab 09 brief asks for are implemented:

* random maximum levels from a fixed seed,
* neighbour lists per layer, every vector present at layer 0,
* construction that links each new vector to up to ``M`` nearest existing
  vectors in each of its layers (exhaustive selection, no pruning),
* query traversal that descends the upper layers greedily and explores several
  candidates at layer 0 with a visited set and a priority queue.
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


class HNSW:
    def __init__(self, M: int = 8, ef_construction: int = 40, seed: int = 42):
        if M < 2:
            raise ValueError("M must be at least 2")
        self.M = int(M)
        self.ef_construction = int(max(ef_construction, M))
        self.mL = 1.0 / math.log(self.M)
        self.rng = np.random.default_rng(seed)
        self.vectors: List[np.ndarray] = []
        self.ids: List[str] = []
        self.levels: List[int] = []
        self.graph: List[Dict[int, List[int]]] = []
        self.entry: Optional[int] = None
        self.max_level = -1
        self.last_trace: List[dict] = []

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _dist(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine distance for L2-normalised vectors: 1 - cosine similarity."""
        return 1.0 - float(np.dot(a, b))

    def _random_level(self) -> int:
        u = max(float(self.rng.random()), 1e-12)
        return int(-math.log(u) * self.mL)

    def _greedy(self, query: np.ndarray, entry_points: List[int], layer: int) -> List[int]:
        """Greedy descent inside one layer: walk to the closest neighbour."""
        best = entry_points[0]
        best_dist = self._dist(query, self.vectors[best])
        improved = True
        while improved:
            improved = False
            for neighbour in self.graph[best].get(layer, []):
                dist = self._dist(query, self.vectors[neighbour])
                if dist < best_dist:
                    best, best_dist = neighbour, dist
                    improved = True
        return [best]

    def _search_layer(
        self, query: np.ndarray, entry_points: List[int], layer: int, ef: int
    ) -> List[Tuple[int, float]]:
        """Beam search inside one layer with a visited set and two heaps."""
        visited = set(entry_points)
        candidates: List[Tuple[float, int]] = []
        results: List[Tuple[float, int]] = []
        for node in entry_points:
            dist = self._dist(query, self.vectors[node])
            heapq.heappush(candidates, (dist, node))
            heapq.heappush(results, (-dist, node))
        while candidates:
            dist, node = heapq.heappop(candidates)
            worst = -results[0][0]
            if len(results) >= ef and dist > worst:
                break
            for neighbour in self.graph[node].get(layer, []):
                if neighbour in visited:
                    continue
                visited.add(neighbour)
                n_dist = self._dist(query, self.vectors[neighbour])
                if len(results) < ef or n_dist < -results[0][0]:
                    heapq.heappush(candidates, (n_dist, neighbour))
                    heapq.heappush(results, (-n_dist, neighbour))
                    if len(results) > ef:
                        heapq.heappop(results)
        ordered = sorted((-d, i) for d, i in results)
        return [(i, d) for d, i in ordered]

    # ------------------------------------------------------------- build side
    def add(self, vector: np.ndarray, item_id: str) -> int:
        index = len(self.vectors)
        self.vectors.append(np.asarray(vector, dtype=np.float64))
        self.ids.append(item_id)
        level = self._random_level()
        self.levels.append(level)
        self.graph.append({layer: [] for layer in range(level + 1)})
        if self.entry is None:
            self.entry = index
            self.max_level = level
            return index

        entry_points = [self.entry]
        for layer in range(self.max_level, level, -1):
            entry_points = self._greedy(self.vectors[index], entry_points, layer)
        for layer in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(
                self.vectors[index], entry_points, layer, self.ef_construction
            )
            neighbours = [node for node, _ in found[: self.M] if node != index]
            self.graph[index][layer] = neighbours
            for neighbour in neighbours:
                back = self.graph[neighbour].setdefault(layer, [])
                if index not in back:
                    back.append(index)
            entry_points = [node for node, _ in found] or entry_points
        if level > self.max_level:
            self.max_level = level
            self.entry = index
        return index

    def build(self, matrix: np.ndarray, ids: List[str]) -> "HNSW":
        for row, item_id in zip(matrix, ids):
            self.add(row, item_id)
        return self

    # ------------------------------------------------------------ query side
    def search(
        self, query: np.ndarray, k: int = 10, ef: int = 50, record_trace: bool = False
    ) -> List[Tuple[str, float]]:
        """Return up to ``k`` distinct ``(id, cosine similarity)`` results."""
        if self.entry is None or k <= 0:
            return []
        ef = max(int(ef), k)
        trace: List[dict] = []
        entry_points = [self.entry]
        trace.append(
            {
                "step": "entry",
                "layer": self.max_level,
                "entry_point": self.ids[self.entry],
                "max_level": self.max_level,
            }
        )
        for layer in range(self.max_level, 0, -1):
            before = entry_points[0]
            entry_points = self._greedy(query, entry_points, layer)
            trace.append(
                {
                    "step": "greedy",
                    "layer": layer,
                    "from": self.ids[before],
                    "to": self.ids[entry_points[0]],
                    "distance": round(self._dist(query, self.vectors[entry_points[0]]), 6),
                }
            )
        found = self._search_layer(query, entry_points, 0, ef)
        trace.append(
            {
                "step": "layer0_search",
                "layer": 0,
                "ef": ef,
                "entry_point": self.ids[entry_points[0]],
                "candidates": len(found),
                "top_k": [self.ids[node] for node, _ in found[:k]],
            }
        )
        if record_trace:
            self.last_trace = trace
        results: List[Tuple[str, float]] = []
        seen = set()
        for node, dist in found:
            item_id = self.ids[node]
            if item_id in seen:
                continue
            seen.add(item_id)
            results.append((item_id, 1.0 - dist))
            if len(results) == k:
                break
        return results

    def layer0_size(self) -> int:
        return sum(1 for level in self.levels if level >= 0)

    def stats(self) -> dict:
        return {
            "vectors": len(self.vectors),
            "M": self.M,
            "ef_construction": self.ef_construction,
            "max_level": self.max_level,
            "levels_histogram": {
                str(level): self.levels.count(level) for level in sorted(set(self.levels))
            },
            "nodes_at_layer0": self.layer0_size(),
        }
