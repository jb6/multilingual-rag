"""Embedding backends.

- `openai`: dense multilingual embeddings (text-embedding-3-small by default).
  Works across languages: a Hebrew question can retrieve an English passage.
- `tfidf`: offline baseline using character n-grams. No API key needed, works
  for Hebrew/French/English text, but only matches within the same language.
  Useful for tests, CI and as a baseline in the evaluation.
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Protocol

import numpy as np


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...
    def save(self, folder: Path) -> None: ...


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=1)

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalize(self.vectorizer.transform(texts).toarray().astype(np.float32))

    def save(self, folder: Path) -> None:
        with open(folder / "tfidf.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)

    @classmethod
    def load(cls, folder: Path) -> "TfidfEmbedder":
        obj = cls()
        with open(folder / "tfidf.pkl", "rb") as f:
            obj.vectorizer = pickle.load(f)
        return obj


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, model: str | None = None, batch_size: int = 64) -> None:
        from openai import OpenAI

        self.client = OpenAI()  # reads OPENAI_API_KEY / OPENAI_BASE_URL
        self.model = model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self.batch_size = batch_size

    def fit(self, texts: list[str]) -> None:  # nothing to fit
        return None

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + self.batch_size])
            vectors.extend(d.embedding for d in resp.data)
        return _normalize(np.array(vectors, dtype=np.float32))

    def save(self, folder: Path) -> None:
        (folder / "embedding_model.txt").write_text(self.model)

    @classmethod
    def load(cls, folder: Path) -> "OpenAIEmbedder":
        return cls(model=(folder / "embedding_model.txt").read_text().strip())


def make_embedder(backend: str) -> Embedder:
    if backend == "tfidf":
        return TfidfEmbedder()
    if backend == "openai":
        return OpenAIEmbedder()
    raise ValueError(f"Unknown embedding backend: {backend}")


def load_embedder(backend: str, folder: Path) -> Embedder:
    return TfidfEmbedder.load(folder) if backend == "tfidf" else OpenAIEmbedder.load(folder)
