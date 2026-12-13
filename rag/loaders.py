"""Load documents from a folder (.md, .txt, .pdf)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".md", ".txt", ".pdf"}


@dataclass
class Document:
    source: str  # file name, used in citations
    text: str


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def load_folder(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    docs: list[Document] = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or not path.is_file():
            continue
        text = _read_pdf(path) if path.suffix.lower() == ".pdf" else path.read_text(encoding="utf-8")
        if text.strip():
            docs.append(Document(source=path.name, text=text))
    if not docs:
        raise ValueError(f"No supported documents found in {folder}")
    return docs
