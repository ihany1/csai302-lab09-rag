#!/usr/bin/env python3
"""Command-line application for the KnowledgeLens semantic search + RAG pipeline.

Examples
--------
    python main.py "What is the purpose of the buffer pool?"
    python main.py "How does ARIES undo a transaction?" --method hnsw --k 3 --debug
    python main.py --ask "Cosine similarity" --chunk-size 200 --overlap 40
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import List

from rag import RagPipeline

DEFAULT_GUIDES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "guides")


def load_documents(root: str) -> List[dict]:
    """Load every Markdown guide under ``root`` as ``{'source', 'text'}``."""
    pattern = os.path.join(root, "**", "*.md")
    documents = []
    for path in sorted(glob.glob(pattern, recursive=True)):
        with open(path, encoding="utf-8") as handle:
            documents.append({"source": os.path.relpath(path, root), "text": handle.read()})
    if not documents:
        raise SystemExit(f"no Markdown guides found under {root}")
    return documents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="*", help="the question to answer")
    parser.add_argument("--ask", dest="question_flag", help="the question to answer (alternative to the positional form)")
    parser.add_argument("--guides", default=DEFAULT_GUIDES, help="directory holding the Markdown guides")
    parser.add_argument("--method", choices=["exact", "hnsw"], default="exact", help="search method")
    parser.add_argument("--k", type=int, default=5, help="number of passages to retrieve")
    parser.add_argument("--ef", type=int, default=50, help="HNSW layer-0 beam width")
    parser.add_argument("--M", type=int, default=8, help="HNSW neighbour count per layer")
    parser.add_argument("--chunk-size", type=int, default=100, help="chunk size in words")
    parser.add_argument("--overlap", type=int, default=20, help="chunk overlap in words")
    parser.add_argument("--min-score", type=float, default=0.15, help="minimum cosine similarity for the evidence rule")
    parser.add_argument("--min-coverage", type=float, default=0.40, help="minimum share of question terms the passages must cover")
    parser.add_argument("--debug", action="store_true", help="show retrieval, the full prompt, the answer and citations")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    return parser


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    question = args.question_flag or " ".join(args.question)
    if not question:
        build_parser().print_help()
        return 2

    pipeline = RagPipeline(
        load_documents(args.guides), chunk_size=args.chunk_size, overlap=args.overlap,
        k=args.k, method=args.method, min_score=args.min_score,
        min_coverage=args.min_coverage, M=args.M, ef=args.ef,
    )
    result = pipeline.ask(question, method=args.method, k=args.k, ef=args.ef, debug=args.debug)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(f"Question: {result['question']}")
    print(f"Method: {result['search_method']}  k={result['k']}  chunk_size={result['chunk_size']}  overlap={result['overlap']}")
    print("\nRanked retrieval:")
    for row in result["retrieved"]:
        print(f"  [{row['marker']}] {row['score']:.4f}  {row['source']}  ({row['heading'] or 'no heading'})")
    if args.debug:
        print("\n--- constructed prompt ---")
        print(result["prompt"])
        if "hnsw_trace" in result:
            print("\n--- HNSW trace ---")
            for step in result["hnsw_trace"]:
                print(f"  {step}")
    print("\nAnswer:")
    print(f"  {result['answer']}")
    if result["citations"]:
        print("\nCitations:")
        for citation in result["citations"]:
            print(f"  [{citation['marker']}] {citation['source']} -> {citation['chunk_id']}")
    print(f"\nEvidence rule: {'passed' if result['evidence_ok'] else 'failed'} ({result['evidence_reason']})")
    return 0 if result["evidence_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
