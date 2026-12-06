"""Retrieval-augmented generation pipeline over the CSAI302 lab guides.

Retrieval is either exact cosine k-NN or the simplified HNSW index. Answer
generation is offline and extractive: the answer is built only from sentences
that appear in the retrieved chunks, and each sentence carries a citation
marker that resolves to one of those chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import search as exact_search
from chunking import Chunk, chunk_documents
from embedding import TfidfEmbedder, tokenize
from hnsw import HNSW

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

INSTRUCTIONS = (
    "Answer the question using only the numbered evidence passages below. "
    "If the evidence does not contain the answer, say that the evidence is "
    "insufficient. Cite every claim with the number of the passage it came "
    "from, for example [2]. Do not use outside knowledge and do not invent "
    "source numbers."
)


@dataclass
class Hit:
    chunk: Chunk
    score: float


class RagPipeline:
    def __init__(self, documents: Sequence[dict], chunk_size: int = 100, overlap: int = 20,
                 k: int = 5, method: str = "exact", min_score: float = 0.15,
                 min_coverage: float = 0.40, M: int = 8, ef: int = 50,
                 ef_construction: int = 40, seed: int = 42):
        if method not in {"exact", "hnsw"}:
            raise ValueError("method must be 'exact' or 'hnsw'")
        self.chunk_size, self.overlap, self.k, self.method = chunk_size, overlap, k, method
        self.min_score, self.min_coverage = min_score, min_coverage
        self.M, self.ef, self.ef_construction, self.seed = M, ef, ef_construction, seed
        self.chunks: List[Chunk] = chunk_documents(documents, chunk_size, overlap)
        if not self.chunks:
            raise ValueError("no chunks were produced from the documents")
        self.embedder = TfidfEmbedder()
        self.matrix = self.embedder.fit_transform([c.embed_text() for c in self.chunks])
        self.chunk_ids = [c.chunk_id for c in self.chunks]
        self.by_id: Dict[str, Chunk] = {c.chunk_id: c for c in self.chunks}
        self.index: Optional[HNSW] = None

    def ensure_hnsw(self) -> HNSW:
        if self.index is None:
            self.index = HNSW(M=self.M, ef_construction=self.ef_construction,
                              seed=self.seed).build(self.matrix, self.chunk_ids)
        return self.index

    def embed_query(self, question: str) -> np.ndarray:
        return self.embedder.transform([question])[0]

    def retrieve(self, question: str, method: Optional[str] = None, k: Optional[int] = None,
                 ef: Optional[int] = None) -> Tuple[List[Hit], str]:
        method = method or self.method
        k = k or self.k
        vector = self.embed_query(question)
        if method == "exact":
            raw = exact_search.exact_knn(self.matrix, self.chunk_ids, vector, k)
        else:
            raw = self.ensure_hnsw().search(vector, k=k, ef=ef or self.ef, record_trace=True)
        return [Hit(self.by_id[cid], score) for cid, score in raw], method

    @staticmethod
    def build_context(hits: Sequence[Hit]) -> str:
        blocks = []
        for number, hit in enumerate(hits, start=1):
            blocks.append(
                f"[{number}] source: {hit.chunk.source} | section: "
                f"{hit.chunk.heading or '(none)'} | score: {hit.score:.3f}\n{hit.chunk.text}"
            )
        return "\n\n".join(blocks)

    def build_prompt(self, question: str, hits: Sequence[Hit]) -> str:
        return ("You are a question-answering assistant for university lab guides.\n\n"
                f"Instructions: {INSTRUCTIONS}\n\n"
                f"Evidence passages:\n{self.build_context(hits)}\n\n"
                f"Question: {question}\n\nAnswer:")

    def check_evidence(self, question: str, hits: Sequence[Hit]) -> Tuple[bool, str, dict]:
        """Documented evidence rule.

        1. The question must have a non-zero embedding.
        2. The best passage must reach ``min_score`` cosine similarity.
        3. The retrieved passages must contain at least ``min_coverage`` of the
           question's known content terms. A similarity score alone is not proof
           that the evidence supports the question.
        """
        vector = self.embed_query(question)
        known = self.embedder.known_terms(question)
        details = {
            "query_norm": float(np.linalg.norm(vector)),
            "top_score": round(hits[0].score, 4) if hits else 0.0,
            "known_terms": known,
            "unknown_terms": self.embedder.unknown_terms(question),
            "min_score": self.min_score,
            "min_coverage": self.min_coverage,
        }
        if details["query_norm"] == 0.0:
            return False, "no usable embedding: none of the question's terms occur in the guides", details
        if not hits:
            return False, "no passages were retrieved", details
        if hits[0].score < self.min_score:
            return (False, f"best passage scores {hits[0].score:.3f}, below the "
                           f"{self.min_score:.2f} threshold", details)
        retrieved_terms = set()
        for hit in hits:
            retrieved_terms.update(tokenize(hit.chunk.text))
        content_terms = sorted(set(tokenize(question)))
        matched = [t for t in content_terms if t in retrieved_terms]
        coverage = (len(matched) / len(content_terms)) if content_terms else 0.0
        details["content_terms"] = content_terms
        details["matched_terms"] = matched
        details["coverage"] = round(coverage, 3)
        if coverage < self.min_coverage:
            return (False, f"retrieved passages cover only {coverage:.0%} of the question's "
                           f"content terms ({len(matched)}/{len(content_terms)}), "
                           f"needs {self.min_coverage:.0%}", details)
        return True, "evidence rule satisfied", details

    @staticmethod
    def _is_prose(sentence: str) -> bool:
        """Reject table rows, code and markup: only prose can support an answer."""
        if "|" in sentence or "`" in sentence or "http" in sentence:
            return False
        if sentence.startswith(("#", "-", "*", ">", "1.", "2.", "3.")):
            return False
        letters = sum(1 for ch in sentence if ch.isalpha())
        return letters >= 0.6 * max(len(sentence), 1)

    def _best_sentences(self, question: str, hits: Sequence[Hit], limit: int = 2):
        """Pick the sentences that best match the question, from the top passages."""
        query_terms = {t for t in tokenize(question) if t in self.embedder.vocab}
        if not query_terms:
            return []
        scored = []
        for number, hit in enumerate(hits[:3], start=1):
            for sentence in SENTENCE_RE.split(hit.chunk.text):
                sentence = sentence.strip()
                if len(sentence.split()) < 6 or not self._is_prose(sentence):
                    continue
                terms = set(tokenize(sentence))
                overlap = terms & query_terms
                if not overlap:
                    continue
                weight = sum(float(self.embedder.idf[self.embedder.vocab[t]]) for t in overlap)
                score = weight * (len(overlap) ** 0.5) / (len(terms) ** 0.5)
                scored.append((score, len(overlap), number, sentence))
        if not scored:
            return []
        best_overlap = max(row[1] for row in scored)
        if best_overlap >= 2:
            scored = [row for row in scored if row[1] >= 2]
        scored.sort(key=lambda row: (-row[0], row[2]))
        return [(row[0], row[2], row[3]) for row in scored[:limit]]

    def generate(self, question: str, hits: Sequence[Hit]) -> dict:
        sentences = self._best_sentences(question, hits)
        if not sentences:
            return {"answer": "The retrieved passages do not contain a usable sentence.",
                    "citations": []}
        lines, citations, used = [], [], set()
        for _, number, sentence in sentences:
            line = f"{sentence} [{number}]"
            if line in lines:
                continue
            lines.append(line)
            if number in used:
                continue
            used.add(number)
            chunk = hits[number - 1].chunk
            citations.append({"marker": number, "chunk_id": chunk.chunk_id,
                              "source": chunk.source, "heading": chunk.heading,
                              "score": round(hits[number - 1].score, 4)})
        return {"answer": "\n".join(lines), "citations": citations}

    def ask(self, question: str, method: Optional[str] = None, k: Optional[int] = None,
            ef: Optional[int] = None, debug: bool = False) -> dict:
        hits, method_used = self.retrieve(question, method=method, k=k, ef=ef)
        ok, reason, details = self.check_evidence(question, hits)
        result = {
            "question": question, "search_method": method_used, "k": k or self.k,
            "chunk_size": self.chunk_size, "overlap": self.overlap,
            "retrieved": [{"marker": i, "chunk_id": h.chunk.chunk_id, "source": h.chunk.source,
                           "heading": h.chunk.heading, "score": round(h.score, 4)}
                          for i, h in enumerate(hits, start=1)],
            "evidence_ok": ok, "evidence_reason": reason, "evidence_details": details,
            "abstained": not ok,
        }
        if ok:
            generation = self.generate(question, hits)
            result["answer"], result["citations"] = generation["answer"], generation["citations"]
        else:
            result["answer"] = "Insufficient evidence: " + reason + ". The guides do not support an answer."
            result["citations"] = []
        if debug:
            result["prompt"] = self.build_prompt(question, hits)
            if method_used == "hnsw" and self.index is not None:
                result["hnsw_trace"] = self.index.last_trace
        return result
