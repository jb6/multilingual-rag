"""A minimal vector index: normalized embeddings in a NumPy matrix + cosine search.

For a few thousand chunks this is fast and has zero infrastructure. The same
interface could be backed by pgvector, FAISS or a hosted vector DB.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder, load_embedder, make_embedder


@dataclass
class Hit:
    chunk: Chunk
    score: float


class VectorIndex:
    def __init__(self, embedder: Embedder, chunks: list[Chunk], matrix: np.ndarray) -> None:
        self.embedder = embedder
        self.chunks = chunks
        self.matrix = matrix

    @classmethod
    def build(cls, chunks: list[Chunk], backend: str = "tfidf") -> "VectorIndex":
        embedder = make_embedder(backend)
        texts = [c.embed_text for c in chunks]
        embedder.fit(texts)
        return cls(embedder, chunks, embedder.embed(texts))

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = self.embedder.embed([query])[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "embeddings.npy", self.matrix)
        (folder / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False, indent=1), encoding="utf-8"
        )
        (folder / "meta.json").write_text(json.dumps({"backend": self.embedder.name, "n_chunks": len(self.chunks)}))
        self.embedder.save(folder)

    @classmethod
    def load(cls, folder: str | Path) -> "VectorIndex":
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text())
        chunks = [Chunk(**c) for c in json.loads((folder / "chunks.json").read_text(encoding="utf-8"))]
        return cls(load_embedder(meta["backend"], folder), chunks, np.load(folder / "embeddings.npy"))
