"""S0 plain RAG (design 7.1): everything as text in one pool, one retrieval, one LLM answer.

The pool is every fare-rule passage plus the request's snapshot of offers rendered as text rows. Both
kinds compete in one hybrid ranking (BM25 + bge-small, RRF); the top k entries go to the LLM, which
answers in the shared final format. No routing, no structured search, no verifier.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np

from prv.baselines.common import FINAL_INSTRUCTIONS, FINAL_SCHEMA, SystemAnswer, final_answer, offer_row
from prv.llm.chat import ChatModel
from prv.rules.bm25 import BM25, tokenize
from prv.rules.corpus import Passage
from prv.rules.dense import Embedder
from prv.rules.retrieve import POOL, rrf
from prv.tools.offer_search import snapshot_options

K = 8
SYSTEM = "You are a travel assistant for travel agents. Use ONLY the numbered context entries. " + FINAL_INSTRUCTIONS


class PlainRAG:
    name = "plain_rag"

    def __init__(self, rule_passages: list[Passage], embedder: Embedder, llm: ChatModel, k: int = K) -> None:
        self.rules = [p.search_text for p in rule_passages]
        self.embedder, self.llm, self.k = embedder, llm, k
        self.rule_vectors = embedder.embed_passages(self.rules) if self.rules else np.zeros((0, 1))

    def _rank(self, query: str, texts: list[str], vectors: np.ndarray) -> list[int]:
        lexical = BM25([tokenize(t) for t in texts]).scores(tokenize(query))
        by_bm25 = [i for i in np.argsort(-lexical, kind="stable") if lexical[i] > 0][:POOL]
        by_dense = list(np.argsort(-(vectors @ self.embedder.embed_query(query)), kind="stable"))[:POOL]
        fused = rrf([[str(i) for i in by_bm25], [str(i) for i in by_dense]])
        return [int(key) for key, _ in fused[: self.k]]

    def run(self, query: str, conn, search_ids: Sequence[str], as_of: date) -> SystemAnswer:
        rows = [offer_row(o) for o in snapshot_options(conn, search_ids)] if search_ids else []
        texts = self.rules + rows
        vectors = np.vstack([self.rule_vectors, self.embedder.embed_passages(rows)]) if rows else self.rule_vectors
        top = self._rank(query, texts, vectors)
        context = "\n".join(f"[{n}] {texts[i]}" for n, i in enumerate(top, start=1))
        reply = self.llm.chat([{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": f"Today is {as_of.isoformat()}.\nContext:\n{context}\n\n"
                                                           f"Request: {query}"}],
                              max_tokens=80, json_schema=FINAL_SCHEMA)
        answer = final_answer(reply)
        answer.steps = [f"retrieve {len(top)}", "answer"]
        return answer
