"""Heading-aware chunking.

Documents are split into sections at Markdown headings, then each section is
packed into chunks of at most `max_chars`, cutting on paragraph boundaries and
carrying `overlap` characters of context from the previous chunk. Every chunk
keeps its section heading so the retriever (and the reader) know where it
came from.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .loaders import Document

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    id: str
    source: str
    heading: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def embed_text(self) -> str:
        """Text sent to the embedder: heading + body gives better retrieval."""
        return f"{self.heading}\n{self.text}" if self.heading else self.text


def _sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        m = HEADING.match(line.strip())
        if m:
            sections.append((m.group(2).strip(), []))
        else:
            sections[-1][1].append(line)
    return [(h, "\n".join(body).strip()) for h, body in sections if "\n".join(body).strip()]


def _pack(paragraphs: list[str], max_chars: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        # A single paragraph longer than max_chars is hard-split.
        while len(para) > max_chars:
            chunks.append(para[:max_chars])
            para = para[max_chars - overlap :]
        if current and len(current) + len(para) + 2 > max_chars:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = (tail + "\n\n" + para).strip() if tail else para
        else:
            current = f"{current}\n\n{para}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_documents(docs: list[Document], max_chars: int = 700, overlap: int = 100) -> list[Chunk]:
    if overlap >= max_chars:
        raise ValueError("overlap must be smaller than max_chars")
    out: list[Chunk] = []
    for doc in docs:
        n = 0
        for heading, body in _sections(doc.text):
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
            for piece in _pack(paragraphs, max_chars, overlap):
                out.append(Chunk(id=f"{doc.source}#{n}", source=doc.source, heading=heading, text=piece))
                n += 1
    return out
