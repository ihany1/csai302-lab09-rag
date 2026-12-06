#!/usr/bin/env python3
"""Run the five RAG evaluation questions and the required comparisons.

The evaluation records, for every question, the retrieved sources and scores,
the answer, its citations, and whether the answer is supported by the source
text. It then compares k = 2 with k = 5 and two chunking configurations
(100/20 and 200/40) on one answerable question.

Support check (automatic and conservative): every citation must resolve to a
chunk that was actually retrieved, and every answer sentence must appear
verbatim inside the chunk its marker points to. An abstention counts as
supported when the evidence rule fired for the stated reason.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Dict, List

from rag import RagPipeline

HERE = os.path.dirname(os.path.abspath(__file__))
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def load_documents(root: str) -> List[dict]:
    documents = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*.md"), recursive=True)):
        with open(path, encoding="utf-8") as handle:
            documents.append({"source": os.path.relpath(path, root), "text": handle.read()})
    return documents


def support_check(result: Dict, pipeline: RagPipeline) -> Dict:
    """Check that citations resolve and that quoted sentences are in their chunks."""
    retrieved_ids = {row["chunk_id"] for row in result["retrieved"]}
    problems = []
    if result["abstained"]:
        return {"supported": True, "abstained": True,
                "reason": "abstained: " + result["evidence_reason"], "problems": []}
    for citation in result["citations"]:
        if citation["chunk_id"] not in retrieved_ids:
            problems.append(f"citation {citation['marker']} points at an unretrieved chunk")
        chunk = pipeline.by_id.get(citation["chunk_id"])
        if chunk is None:
            problems.append(f"citation {citation['marker']} does not resolve to a chunk")
    by_marker = {c["marker"]: c["chunk_id"] for c in result["citations"]}
    for sentence in result["answer"].splitlines():
        sentence = sentence.strip()
        if not sentence:
            continue
        markers = re.findall(r"\[(\d+)\]", sentence)
        if not markers:
            problems.append(f"sentence without a citation: {sentence[:60]}...")
            continue
        text = re.sub(r"\s*\[\d+\]\s*$", "", sentence).strip()
        for marker in markers:
            chunk_id = by_marker.get(int(marker))
            if chunk_id is None:
                problems.append(f"marker [{marker}] has no citation entry")
                continue
            if text and text not in pipeline.by_id[chunk_id].text:
                problems.append(f"quoted text not found in {chunk_id}: {text[:60]}...")
    return {"supported": not problems, "abstained": False,
            "reason": "all cited sentences appear verbatim in the cited chunks" if not problems else "; ".join(problems),
            "problems": problems}


def run_questions(pipeline: RagPipeline, questions: List[Dict], k: int) -> List[Dict]:
    rows = []
    for item in questions:
        result = pipeline.ask(item["question"], k=k)
        check = support_check(result, pipeline)
        sources = sorted({row["source"] for row in result["retrieved"]})
        expected = set(item["expected_sources"])
        if item["answerable"]:
            hit = bool(expected & set(sources))
        else:
            hit = result["abstained"]
        rows.append({
            "id": item["id"], "type": item["type"], "question": item["question"],
            "answerable": item["answerable"], "expected_sources": item["expected_sources"],
            "retrieved_sources": sources,
            "retrieved": result["retrieved"],
            "answer": result["answer"],
            "citations": result["citations"],
            "abstained": result["abstained"],
            "evidence_reason": result["evidence_reason"],
            "support": check,
            "expected_source_retrieved": hit,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default=os.path.join(HERE, "rag_questions.json"))
    parser.add_argument("--guides", default=os.path.join(HERE, "data", "guides"))
    parser.add_argument("--out", default=os.path.join(HERE, "rag_eval_results.json"))
    args = parser.parse_args()

    spec = json.load(open(args.questions, encoding="utf-8"))
    documents = load_documents(args.guides)
    k = spec.get("k", 5)
    base = RagPipeline(documents, chunk_size=spec["chunk_size"], overlap=spec["overlap"],
                       k=k, method=spec["method"])
    rows = run_questions(base, spec["questions"], k)

    print(f"corpus: {len(documents)} guides, {len(base.chunks)} chunks, vocab {base.embedder.dim}")
    print(f"\n{'id':<4}{'type':<22}{'top score':>10}{'abstained':>11}{'expected hit':>14}{'supported':>11}")
    for row in rows:
        top = row["retrieved"][0]["score"] if row["retrieved"] else 0.0
        print(f"{row['id']:<4}{row['type']:<22}{top:>10}{str(row['abstained']):>11}"
              f"{str(row['expected_source_retrieved']):>14}{str(row['support']['supported']):>11}")

    print("\nDetails:")
    for row in rows:
        print(f"\n[{row['id']}] {row['question']}")
        print(f"  retrieved: {[r['source'] + ' ' + format(r['score'], '.3f') for r in row['retrieved'][:3]]}")
        print(f"  answer: {row['answer'][:220]}")
        print(f"  citations: {[(c['marker'], c['chunk_id']) for c in row['citations']]}")
        print(f"  support: {row['support']['reason'][:160]}")

    comparison = {}
    target = next(row for row in rows if row["answerable"] and len(row["expected_sources"]) == 1)
    target_spec = next(q for q in spec["questions"] if q["id"] == target["id"])
    print(f"\nComparison on {target['id']}: {target['question']}")
    for k_value in (2, 5):
        result = base.ask(target_spec["question"], k=k_value)
        check = support_check(result, base)
        comparison[f"k={k_value}"] = {
            "retrieved": result["retrieved"], "answer": result["answer"],
            "abstained": result["abstained"], "support": check,
            "expected_source_retrieved": bool(set(target_spec["expected_sources"]) &
                                              {r["source"] for r in result["retrieved"]}),
        }
        print(f"  k={k_value}: sources={[r['source'] for r in result['retrieved']]} "
              f"abstained={result['abstained']} supported={check['supported']}")

    chunking = {}
    for size, overlap in ((100, 20), (200, 40)):
        variant = RagPipeline(documents, chunk_size=size, overlap=overlap, k=k, method=spec["method"])
        result = variant.ask(target_spec["question"], k=k)
        check = support_check(result, variant)
        chunking[f"{size}/{overlap}"] = {
            "chunks": len(variant.chunks), "retrieved": result["retrieved"],
            "answer": result["answer"], "abstained": result["abstained"], "support": check,
            "expected_source_retrieved": bool(set(target_spec["expected_sources"]) &
                                              {r["source"] for r in result["retrieved"]}),
        }
        print(f"  chunk {size}/{overlap}: {len(variant.chunks)} chunks, "
              f"top={result['retrieved'][0]['score']:.3f} "
              f"source={result['retrieved'][0]['source']} supported={check['supported']}")

    payload = {
        "corpus": {"guides": len(documents), "chunks": len(base.chunks),
                   "vocab": base.embedder.dim, "chunk_size": spec["chunk_size"],
                   "overlap": spec["overlap"], "method": spec["method"], "k": k},
        "questions": rows, "comparisons": {"k": comparison, "chunking": chunking},
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"\nwrote {args.out}")
    failures = [row["id"] for row in rows if not (row["support"]["supported"] and row["expected_source_retrieved"])]
    print(f"rows failing a check: {failures or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
