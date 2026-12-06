#!/usr/bin/env python3
"""Vector search experiment: exact k-NN versus HNSW at ef = 10 and ef = 50.

Generates 1,000+ normalised random vectors with a fixed seed, then reports mean
recall@10 against exact search and mean query time for each setting.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import List

import numpy as np

import search as exact_search
from hnsw import HNSW


def build_data(n_vectors: int, dim: int, n_queries: int, seed: int):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n_vectors, dim))
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    queries = rng.normal(size=(n_queries, dim))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return data, queries


def recall_at_k(approx: List[str], exact: List[str]) -> float:
    if not exact:
        return 0.0
    return len(set(approx) & set(exact)) / len(set(exact))


def run(n_vectors: int = 1200, dim: int = 32, n_queries: int = 10, k: int = 10,
        M: int = 8, ef_values=(10, 50), seed: int = 42) -> dict:
    data, queries = build_data(n_vectors, dim, n_queries, seed)
    ids = [f"v{i:04d}" for i in range(n_vectors)]

    started = time.perf_counter()
    index = HNSW(M=M, ef_construction=40, seed=seed).build(data, ids)
    build_seconds = time.perf_counter() - started

    rows = []
    exact_results = []
    started = time.perf_counter()
    for query in queries:
        exact_results.append([cid for cid, _ in exact_search.exact_knn(data, ids, query, k)])
    exact_seconds = (time.perf_counter() - started) / len(queries)
    rows.append({"setting": f"exact k-NN (k={k})", "mean_recall@10": 1.0,
                 "mean_query_ms": round(exact_seconds * 1000, 3)})

    for ef in ef_values:
        recalls, times = [], []
        for query, reference in zip(queries, exact_results):
            started = time.perf_counter()
            approx = [cid for cid, _ in index.search(query, k=k, ef=ef)]
            times.append(time.perf_counter() - started)
            recalls.append(recall_at_k(approx, reference))
        rows.append({"setting": f"HNSW M={M} ef={ef} (k={k})",
                     "mean_recall@10": round(float(np.mean(recalls)), 4),
                     "mean_query_ms": round(float(np.mean(times)) * 1000, 3)})

    trace = []
    if index.search(queries[0], k=k, ef=50, record_trace=True):
        trace = index.last_trace
    return {
        "n_vectors": n_vectors, "dim": dim, "n_queries": n_queries, "k": k, "M": M,
        "seed": seed, "build_seconds": round(build_seconds, 3),
        "index_stats": index.stats(), "results": rows, "hnsw_query_trace": trace,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", type=int, default=1200)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--queries", type=int, default=10)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--M", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = run(args.vectors, args.dim, args.queries, args.k, args.M, seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"vectors={report['n_vectors']} dim={report['dim']} queries={report['n_queries']} k={report['k']} M={report['M']}")
    print(f"build time: {report['build_seconds']} s   index: {report['index_stats']}")
    print(f"\n{'setting':<28}{'mean recall@10':>16}{'mean query ms':>16}")
    for row in report["results"]:
        print(f"{row['setting']:<28}{row['mean_recall@10']:>16}{row['mean_query_ms']:>16}")
    print("\nHNSW query trace (first query, ef=50):")
    for step in report["hnsw_query_trace"]:
        print(f"  {step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
