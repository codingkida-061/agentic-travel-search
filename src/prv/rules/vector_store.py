"""The vector database for the agent's retrieval (RAG): Qdrant in local file mode, no server to run.

Each chunk is one point: its embedding plus the whole `Passage` as payload, tagged with a `kind`
("fare_rule" today; "portal_help" and others share the database without mixing into each other's
results). `index` is a sync: new chunks are embedded and added, chunks no longer in the corpus are
removed, unchanged ones are left alone, so a restart or a rebuild embeds only what changed.

`StoreRetriever` is the Phase 3 retriever with its vectors in the database: BM25 over the stored chunks,
the dense ranking and the airline filter answered by Qdrant, fused the same way. Its results equal
`RuleRetriever`'s (tested), so the retrieval numbers of design 13.11 carry over.

    uv run python -m prv.rules.vector_store --data data     # build or sync data/interim/vector_db

Local file mode allows one process at a time on a database folder; a deployment with several workers
points the same code at a Qdrant server instead (`VectorStore(url=...)`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from prv.rules.bm25 import BM25, tokenize
from prv.rules.corpus import Passage
from prv.rules.dense import Embedder
from prv.rules.retrieve import POOL, RuleRetriever, top_passages

COLLECTION = "chunks"
FARE_RULE = "fare_rule"
_BATCH = 256


def _point_id(kind: str, passage_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{kind}:{passage_id}"))


def _digest(passage: Passage) -> str:
    return hashlib.sha1(json.dumps(asdict(passage), sort_keys=True).encode()).hexdigest()


def _passage(payload: dict) -> Passage:
    fields = payload["passage"]
    return Passage(**{**fields, "carriers": tuple(fields["carriers"]), "fare_bases": tuple(fields["fare_bases"]),
                      "traces": tuple(fields["traces"])})


class VectorStore:
    def __init__(self, path: Path | str | None, embedder: Embedder, url: str | None = None) -> None:
        self.embedder = embedder
        if url:
            self.client = QdrantClient(url=url)
        elif str(path) == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            Path(path).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))

    def close(self) -> None:
        self.client.close()

    def _kind(self, kind: str) -> models.Filter:
        return models.Filter(must=[models.FieldCondition(key="kind", match=models.MatchValue(value=kind))])

    def _points(self, kind: str) -> list:
        if not self.client.collection_exists(COLLECTION):
            return []
        found, offset = [], None
        while True:
            batch, offset = self.client.scroll(COLLECTION, scroll_filter=self._kind(kind), limit=_BATCH,
                                               offset=offset, with_payload=True, with_vectors=False)
            found += batch
            if offset is None:
                return found

    def passages(self, kind: str = FARE_RULE) -> list[Passage]:
        """The stored chunks of a kind, in the order they were indexed."""
        return [_passage(p.payload) for p in sorted(self._points(kind), key=lambda p: p.payload["order"])]

    def index(self, passages: list[Passage], kind: str = FARE_RULE) -> dict:
        """Make the stored chunks of `kind` equal to `passages`; embeds only the new ones."""
        stored = {p.id: p.payload for p in self._points(kind)}
        wanted = {_point_id(kind, p.passage_id): (order, p) for order, p in enumerate(passages)}
        new = [(pid, order, p) for pid, (order, p) in wanted.items() if pid not in stored]
        if new:
            # one embedding call for everything new: a first build then hits the on-disk embedding cache
            vectors = np.asarray(self.embedder.embed_passages([p.search_text for _, _, p in new]), dtype=np.float32)
            if not self.client.collection_exists(COLLECTION):
                self.client.create_collection(COLLECTION, vectors_config=models.VectorParams(
                    size=vectors.shape[1], distance=models.Distance.COSINE))
            for start in range(0, len(new), _BATCH):
                self.client.upsert(COLLECTION, points=[
                    models.PointStruct(id=pid, vector=vector.tolist(), payload=self._payload(kind, order, p))
                    for (pid, order, p), vector in zip(new[start:start + _BATCH], vectors[start:start + _BATCH],
                                                       strict=True)])
        for pid, (order, p) in wanted.items():  # same text, changed position or metadata: payload only
            old = stored.get(pid)
            if old is not None and (old["order"] != order or old["digest"] != _digest(p)):
                self.client.overwrite_payload(COLLECTION, payload=self._payload(kind, order, p), points=[pid])
        gone = [pid for pid in stored if pid not in wanted]
        if gone:
            self.client.delete(COLLECTION, points_selector=models.PointIdsList(points=gone))
        return {"added": len(new), "removed": len(gone), "total": len(wanted)}

    @staticmethod
    def _payload(kind: str, order: int, passage: Passage) -> dict:
        return {"kind": kind, "order": order, "digest": _digest(passage), "passage_id": passage.passage_id,
                "carriers": list(passage.carriers), "passage": asdict(passage)}

    def dense_ranking(self, query: str, carrier: str | None, limit: int, kind: str = FARE_RULE) -> list[str]:
        """Passage ids by embedding similarity, best first; the airline filter runs in the database. Equal
        scores keep the indexed order, as the in-memory retriever's stable sort does."""
        if not self.client.collection_exists(COLLECTION):
            return []
        must = list(self._kind(kind).must)
        if carrier is not None:
            must.append(models.FieldCondition(key="carriers", match=models.MatchAny(any=[carrier])))
        vector = np.asarray(self.embedder.embed_query(query), dtype=np.float32).tolist()
        points = self.client.query_points(COLLECTION, query=vector, query_filter=models.Filter(must=must),
                                          limit=limit, with_payload=["passage_id", "order"]).points
        points.sort(key=lambda p: (-round(p.score, 6), p.payload["order"]))
        return [p.payload["passage_id"] for p in points]


class StoreRetriever(RuleRetriever):
    """`RuleRetriever` over the chunks of a `VectorStore`: nothing is embedded when it starts."""

    def __init__(self, store: VectorStore, kind: str = FARE_RULE) -> None:
        self.store, self.kind = store, kind
        self.passages = store.passages(kind)
        self.embedder = store.embedder
        self.bm25 = BM25([tokenize(p.search_text) for p in self.passages])
        self._index = {p.passage_id: i for i, p in enumerate(self.passages)}

    def _dense(self, query: str, carrier: str | None, allowed: np.ndarray) -> list[int]:
        return [self._index[pid] for pid in self.store.dense_ranking(query, carrier, POOL, self.kind)
                if pid in self._index]


def rules_tool(retriever: RuleRetriever):
    """The `rules(query, carrier, k)` callable `PortalTools.fare_rules_search` uses."""
    return lambda query, carrier, k: top_passages(retriever, query, k, carrier)


def main(argv: list[str] | None = None) -> int:
    from prv.rules.corpus import build_corpus, load_records
    from prv.rules.dense import CachedEmbedder, FastEmbedder

    parser = argparse.ArgumentParser(description="Build or sync the vector database from the fare-rule corpus")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    interim = args.data / "interim"
    passages = build_corpus(load_records(interim / "fare_rules.jsonl"))
    store = VectorStore(interim / "vector_db", CachedEmbedder(FastEmbedder(), interim / "rule_vectors"))
    print(f"{len(passages)} fare-rule chunks:", store.index(passages))
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
