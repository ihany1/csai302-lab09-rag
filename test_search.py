#!/usr/bin/env python3
"""Executable tests for the KnowledgeLens search and RAG pipeline.

Run with either:

    python test_search.py
    python -m pytest test_search.py

The tests cover the five areas the Lab 09 brief asks for: exact ranking, HNSW
results, chunking, citation validity and RAG abstention.
"""

from __future__ import annotations

import glob
import os
import unittest

import numpy as np

import search as exact_search
from chunking import chunk_documents, chunk_markdown
from hnsw import HNSW
from rag import RagPipeline

HERE = os.path.dirname(os.path.abspath(__file__))
GUIDES = os.path.join(HERE, "data", "guides")


def load_guides():
    documents = []
    for path in sorted(glob.glob(os.path.join(GUIDES, "**", "*.md"), recursive=True)):
        with open(path, encoding="utf-8") as handle:
            documents.append({"source": os.path.relpath(path, GUIDES), "text": handle.read()})
    return documents


class ExactSearchTest(unittest.TestCase):
    """1. Exact search returns the true ranking, not an approximation."""

    def test_ranking_matches_brute_force(self):
        rng = np.random.default_rng(7)
        matrix = rng.normal(size=(40, 8))
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        query = matrix[3].copy()
        ids = [f"row{i}" for i in range(40)]

        results = exact_search.exact_knn(matrix, ids, query, k=5)
        self.assertEqual(results[0][0], "row3")
        self.assertAlmostEqual(results[0][1], 1.0, places=9)

        brute = sorted(zip(ids, matrix @ query), key=lambda row: -row[1])[:5]
        self.assertEqual([r[0] for r in results], [b[0] for b in brute])
        for (_, got), (_, want) in zip(results, brute):
            self.assertAlmostEqual(got, want, places=9)

    def test_k_is_distinct_and_respected(self):
        rng = np.random.default_rng(11)
        matrix = rng.normal(size=(25, 6))
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        ids = ["same"] * 5 + [f"row{i}" for i in range(20)]
        results = exact_search.exact_knn(matrix, ids, matrix[0], k=4)
        self.assertLessEqual(len(results), 4)
        self.assertEqual(len({cid for cid, _ in results}), len(results))


class HnswTest(unittest.TestCase):
    """2. HNSW returns the same neighbourhood as exact search at a wide beam."""

    def setUp(self):
        rng = np.random.default_rng(42)
        self.matrix = rng.normal(size=(300, 32))
        self.matrix /= np.linalg.norm(self.matrix, axis=1, keepdims=True)
        self.ids = [f"v{i:03d}" for i in range(300)]
        self.index = HNSW(M=8, ef_construction=40, seed=42).build(self.matrix, self.ids)

    def test_every_vector_is_at_layer0(self):
        self.assertEqual(self.index.layer0_size(), len(self.ids))
        for node, layers in enumerate(self.index.graph):
            self.assertIn(0, layers, f"vector {node} is missing from layer 0")

    def test_results_agree_with_exact_search(self):
        for query in self.matrix[:5]:
            want = [cid for cid, _ in exact_search.exact_knn(self.matrix, self.ids, query, k=10)]
            got = [cid for cid, _ in self.index.search(query, k=10, ef=50)]
            self.assertEqual(got[0], want[0])
            self.assertGreaterEqual(len(set(got) & set(want)), 8)

    def test_recall_improves_with_ef(self):
        recalls = {}
        for ef in (10, 50):
            hits = 0
            for query in self.matrix[:10]:
                want = {cid for cid, _ in exact_search.exact_knn(self.matrix, self.ids, query, k=10)}
                got = {cid for cid, _ in self.index.search(query, k=10, ef=ef)}
                hits += len(got & want) / len(want)
            recalls[ef] = hits / 10
        self.assertGreaterEqual(recalls[50], recalls[10])
        self.assertGreaterEqual(recalls[50], 0.9)

    def test_trace_records_layers(self):
        self.index.search(self.matrix[0], k=5, ef=50, record_trace=True)
        steps = [step["step"] for step in self.index.last_trace]
        self.assertEqual(steps[0], "entry")
        self.assertEqual(steps[-1], "layer0_search")


class ChunkingTest(unittest.TestCase):
    """3. Chunking respects the configured size, overlap and headings."""

    def test_chunk_size_and_no_empty_chunks(self):
        documents = load_guides()
        for size, overlap in ((100, 20), (200, 40)):
            chunks = chunk_documents(documents, size, overlap)
            self.assertGreater(len(chunks), 50)
            for chunk in chunks:
                self.assertTrue(chunk.text.strip(), f"empty chunk {chunk.chunk_id}")
                self.assertLessEqual(len(chunk.text.split()), size + 40)
            self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))

    def test_overlap_creates_shared_text(self):
        text = "# Section\n\n" + " ".join(
            f"Sentence number {i} explains a database concept." for i in range(60)
        )
        chunks = chunk_markdown(text, "x.md", chunk_size=40, overlap=15)
        self.assertGreater(len(chunks), 2)
        first_words = set(chunks[0].text.split())
        second_words = set(chunks[1].text.split())
        self.assertTrue(first_words & second_words, "consecutive chunks do not overlap")

    def test_heading_breadcrumb_is_preserved(self):
        text = ("# Top\n\nIntro paragraph about pages and buffers.\n\n"
                "## Nested\n\nNested paragraph about replacement policies.\n")
        chunks = chunk_markdown(text, "y.md", chunk_size=50, overlap=10)
        headings = [chunk.heading for chunk in chunks]
        self.assertTrue(any("Top" in h for h in headings))
        self.assertTrue(any("Top > Nested" in h for h in headings))


class CitationTest(unittest.TestCase):
    """4. Every citation resolves to a retrieved chunk and quotes it verbatim."""

    @classmethod
    def setUpClass(cls):
        cls.pipeline = RagPipeline(load_guides(), chunk_size=100, overlap=20)

    def test_citations_resolve_and_quote_the_source(self):
        result = self.pipeline.ask("What does the LSN represent in the ARIES model?")
        self.assertFalse(result["abstained"])
        self.assertTrue(result["citations"])
        retrieved = {row["chunk_id"] for row in result["retrieved"]}
        by_marker = {c["marker"]: c["chunk_id"] for c in result["citations"]}
        for line in result["answer"].splitlines():
            marker = int(line.rsplit("[", 1)[1].rstrip("]"))
            self.assertIn(marker, by_marker)
            chunk_id = by_marker[marker]
            self.assertIn(chunk_id, retrieved)
            quoted = line.rsplit(" [", 1)[0].strip()
            self.assertIn(quoted, self.pipeline.by_id[chunk_id].text)

    def test_prompt_lists_the_retrieved_passages(self):
        result = self.pipeline.ask("How does ARIES undo a transaction?", debug=True)
        self.assertIn("Evidence passages:", result["prompt"])
        self.assertIn(result["retrieved"][0]["source"], result["prompt"])
        self.assertIn(result["question"], result["prompt"])


class AbstentionTest(unittest.TestCase):
    """5. The pipeline refuses when the guides cannot support an answer."""

    @classmethod
    def setUpClass(cls):
        cls.pipeline = RagPipeline(load_guides(), chunk_size=100, overlap=20)

    def test_unrelated_question_abstains(self):
        result = self.pipeline.ask("What is the recommended daily water intake for adults?")
        self.assertTrue(result["abstained"])
        self.assertEqual(result["citations"], [])
        self.assertIn("Insufficient evidence", result["answer"])

    def test_answerable_question_does_not_abstain(self):
        result = self.pipeline.ask("Why can a log-structured merge tree write sequentially?")
        self.assertFalse(result["abstained"])
        self.assertTrue(result["answer"])

    def test_unknown_vocabulary_abstains(self):
        result = self.pipeline.ask("zzqqxx flurbinate wobblesprocket")
        self.assertTrue(result["abstained"])
        self.assertIn("no usable embedding", result["evidence_reason"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
