"""Fare-rule retrieval: BM25, dense (bge-small) and their reciprocal rank fusion (RRF).

Each mode ranks passages, then keeps each document's best passage, so results are documents in rank
order. `carrier` is a hard metadata filter applied before ranking: only documents seen for that
carrier compete.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from prv.rules.bm25 import BM25, tokenize
from prv.rules.corpus import Passage
from prv.rules.dense import Embedder

RRF_K = 60
POOL = 50  # passages each ranker contributes to the fusion
MODES = ("bm25", "dense", "hybrid")


@dataclass(frozen=True)
class Hit:
    rank: int
    doc_id: str
    passage: Passage
    score: float


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fused (key, score) best first: score = sum over rankings of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class RuleRetriever:
    def __init__(self, passages: list[Passage], embedder: Embedder) -> None:
        self.passages = passages
        self.embedder = embedder
        self.bm25 = BM25([tokenize(p.search_text) for p in passages])
        self.vectors = embedder.embed_passages([p.search_text for p in passages]) if passages else np.zeros((0, 1))

    def _allowed(self, carrier: str | None) -> np.ndarray:
        if carrier is None:
            return np.ones(len(self.passages), dtype=bool)
        return np.array([carrier in p.carriers for p in self.passages], dtype=bool)

    def _order(self, scores: np.ndarray, allowed: np.ndarray) -> list[int]:
        index = [i for i in np.argsort(-scores, kind="stable") if allowed[i]]
        return index[:POOL]

    def _dense(self, query: str, carrier: str | None, allowed: np.ndarray) -> list[int]:
        """Passage indexes by embedding similarity (a vector database answers this in `StoreRetriever`)."""
        return self._order(self.vectors @ self.embedder.embed_query(query), allowed)

    def search(self, query: str, k: int = 10, mode: str = "hybrid", carrier: str | None = None,
               per_doc: bool = True) -> list[Hit]:
        """Top-k documents (each by its best passage), or with `per_doc=False` the top-k passages."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; one of {MODES}")
        allowed = self._allowed(carrier)
        if not allowed.any():
            return []
        rankings = []
        if mode in ("bm25", "hybrid"):
            lexical = self.bm25.scores(tokenize(query))
            rankings.append(self._order(lexical, allowed & (lexical > 0)))  # no shared term: not ranked
        if mode in ("dense", "hybrid"):
            rankings.append(self._dense(query, carrier, allowed))
        fused = rrf([[self.passages[i].passage_id for i in ranking] for ranking in rankings])
        by_id = {p.passage_id: p for p in self.passages}
        hits: list[Hit] = []
        seen: set[str] = set()
        for passage_id, score in fused:
            passage = by_id[passage_id]
            if per_doc and passage.doc_id in seen:
                continue
            seen.add(passage.doc_id)
            hits.append(Hit(rank=len(hits) + 1, doc_id=passage.doc_id, passage=passage, score=score))
            if len(hits) == k:
                break
        return hits


def top_passages(retriever: RuleRetriever, query: str, k: int, carrier: str | None = None) -> list[Hit]:
    """The top-k passages by BM25, filled up from the dense ranking when the query shares too few words with
    the rules (BM25 ranks only passages with a shared term). Used by the policy answerer and the baselines."""
    hits = retriever.search(query, k=k, mode="bm25", carrier=carrier, per_doc=False)
    if len(hits) < k:
        seen = {h.passage.passage_id for h in hits}
        hits += [h for h in retriever.search(query, k=k, mode="dense", carrier=carrier, per_doc=False)
                 if h.passage.passage_id not in seen][: k - len(hits)]
    return hits
