"""Okapi BM25 over lower-cased alphanumeric tokens (ATPCO text is upper case; queries are not)."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """'TICKET IS NON-REFUNDABLE.' -> ['ticket', 'is', 'non', 'refundable']"""
    return _TOKEN.findall(text.lower())


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(doc) for doc in docs]
        self.lengths = np.array([len(doc) for doc in docs], dtype=float)
        self.avg = float(self.lengths.mean()) if len(docs) else 0.0
        df = Counter(token for doc in docs for token in set(doc))
        n = len(docs)
        self.idf = {token: math.log(1 + (n - count + 0.5) / (count + 0.5)) for token, count in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / (self.avg or 1.0))
        for token in set(query):
            idf = self.idf.get(token)
            if idf is None:
                continue
            tf = np.array([counts.get(token, 0) for counts in self.tf], dtype=float)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out
