"""Dense embeddings with bge-small-en-v1.5 (ONNX through fastembed: no torch, runs on a CPU).

Models are downloaded once from the Hugging Face Hub into `PRV_MODEL_DIR` (default `data/models`,
git-ignored) and then used offline. bge v1.5 expects queries to carry an instruction prefix; passages
do not.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Protocol

import numpy as np

BGE_SMALL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def model_dir() -> Path:
    return Path(os.environ.get("PRV_MODEL_DIR") or "data/models")


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    name = "bge-small-en-v1.5"

    def __init__(self, model: str = BGE_SMALL, cache_dir: Path | None = None) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model, cache_dir=str(cache_dir or model_dir()))

    @staticmethod
    def _normalise(vectors) -> np.ndarray:
        matrix = np.asarray(list(vectors), dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0, 1, norms)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._normalise(self.model.embed(texts))

    def embed_query(self, text: str) -> np.ndarray:
        return self._normalise(self.model.embed([QUERY_PREFIX + text]))[0]


class CachedEmbedder:
    """Passage embeddings saved to `folder`, keyed by a hash of the model and every text, so a restart
    with the same corpus does not embed it again (it takes minutes on a CPU). Queries are not cached."""

    def __init__(self, inner: Embedder, folder: Path | str) -> None:
        self.inner, self.folder = inner, Path(folder)
        self.name = inner.name

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        key = hashlib.sha256("".join([self.name, *texts]).encode("utf-8")).hexdigest()[:24]
        path = self.folder / f"{key}.npy"
        if path.exists():
            return np.load(path)
        vectors = self.inner.embed_passages(texts)
        self.folder.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

    def embed_query(self, text: str) -> np.ndarray:
        return self.inner.embed_query(text)
