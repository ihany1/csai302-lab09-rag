"""TF-IDF embeddings with L2 normalisation (cosine similarity == dot product)."""

from __future__ import annotations

import math
import re
from typing import Dict, List, Sequence

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = set(
    """a an the of to in for on and or is are was were be been being with as by that this
    these those it its from at into than then so such which who whom what when where how why
    not no if but do does did can could may might must should would will shall we you your our
    their his her they them i he she also any all each other some more most very""".split()
)


def tokenize(text: str) -> List[str]:
    """Lower-case alphanumeric tokens with stopwords removed."""
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


class TfidfEmbedder:
    """Deterministic TF-IDF vectoriser.

    Term frequencies are sublinear (``1 + log tf``) and multiplied by a smoothed
    inverse document frequency. Every row is L2 normalised, so the dot product of
    two rows is their cosine similarity.
    """

    def __init__(self, min_df: int = 1):
        self.min_df = min_df
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0)

    def fit(self, texts: Sequence[str]) -> "TfidfEmbedder":
        doc_freq: Dict[str, int] = {}
        for text in texts:
            for term in set(tokenize(text)):
                doc_freq[term] = doc_freq.get(term, 0) + 1
        terms = sorted(t for t, c in doc_freq.items() if c >= self.min_df)
        self.vocab = {term: i for i, term in enumerate(terms)}
        n_docs = len(texts)
        self.idf = np.array(
            [math.log((1 + n_docs) / (1 + doc_freq[t])) + 1.0 for t in terms], dtype=np.float64
        )
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), len(self.vocab)), dtype=np.float64)
        for row, text in enumerate(texts):
            counts: Dict[int, int] = {}
            for term in tokenize(text):
                col = self.vocab.get(term)
                if col is not None:
                    counts[col] = counts.get(col, 0) + 1
            for col, count in counts.items():
                matrix[row, col] = (1.0 + math.log(count)) * self.idf[col]
        norms = np.linalg.norm(matrix, axis=1)
        norms[norms == 0.0] = 1.0
        return matrix / norms[:, None]

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        return self.fit(texts).transform(texts)

    @property
    def dim(self) -> int:
        return len(self.vocab)

    def known_terms(self, text: str) -> List[str]:
        return [t for t in tokenize(text) if t in self.vocab]

    def unknown_terms(self, text: str) -> List[str]:
        return sorted({t for t in tokenize(text) if t not in self.vocab})
