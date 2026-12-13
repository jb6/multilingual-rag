"""End-to-end pipeline: ingest documents -> index; question -> retrieve -> answer."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_documents
from .generate import Answer, generate_answer, llm_available
from .index import Hit, VectorIndex
from .loaders import load_folder


def ingest(docs_dir: str | Path, index_dir: str | Path, backend: str = "tfidf",
           max_chars: int = 700, overlap: int = 100) -> VectorIndex:
    docs = load_folder(docs_dir)
    chunks = chunk_documents(docs, max_chars=max_chars, overlap=overlap)
    index = VectorIndex.build(chunks, backend=backend)
    index.save(index_dir)
    return index


@dataclass
class Result:
    question: str
    hits: list[Hit]
    answer: Answer | None = None
    sources: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer.model_dump() if self.answer else None,
            "sources": self.sources,
        }


def ask(index: VectorIndex, question: str, k: int = 4, use_llm: bool | None = None, client=None) -> Result:
    hits = index.search(question, k=k)
    sources = [
        {"n": i, "id": h.chunk.id, "source": h.chunk.source, "heading": h.chunk.heading,
         "score": round(h.score, 4), "text": h.chunk.text}
        for i, h in enumerate(hits, start=1)
    ]
    if use_llm is None:
        use_llm = llm_available() or client is not None
    answer = generate_answer(question, hits, client=client) if use_llm else None
    return Result(question=question, hits=hits, answer=answer, sources=sources)
