"""Evaluation harness.

Retrieval metrics (no LLM needed):
- hit@k: the expected source document is among the top-k chunks
- MRR:   mean reciprocal rank of the first chunk from the expected source

Answer metrics (with an LLM):
- citation validity: every citation points to a retrieved passage
- citation accuracy: at least one cited passage comes from the expected source
- abstention accuracy: unanswerable questions get found=false,
  answerable ones get found=true
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .index import VectorIndex
from .pipeline import ask


@dataclass
class EvalItem:
    question: str
    lang: str
    expected_source: str | None  # None = unanswerable from the documents
    note: str = ""


def load_eval_set(path: str | Path) -> list[EvalItem]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(EvalItem(**json.loads(line)))
    return items


def evaluate(index: VectorIndex, items: list[EvalItem], k: int = 4, use_llm: bool = False, client=None) -> dict:
    rows = []
    for it in items:
        res = ask(index, it.question, k=k, use_llm=use_llm, client=client)
        sources = [h.chunk.source for h in res.hits]
        row = {"question": it.question, "lang": it.lang, "expected": it.expected_source, "retrieved": sources}
        if it.expected_source:
            rank = next((i + 1 for i, s in enumerate(sources) if s == it.expected_source), None)
            row["hit"] = rank is not None
            row["rr"] = 1.0 / rank if rank else 0.0
        if res.answer is not None:
            a = res.answer
            row["found"] = a.found
            row["citations"] = a.citations
            row["abstention_ok"] = a.found == (it.expected_source is not None)
            if it.expected_source and a.found:
                row["citation_ok"] = any(sources[c - 1] == it.expected_source for c in a.citations)
        rows.append(row)

    answerable = [r for r in rows if r["expected"]]
    summary = {
        "backend": index.embedder.name,
        "k": k,
        "n_questions": len(rows),
        f"hit@{k}": round(sum(r["hit"] for r in answerable) / len(answerable), 3),
        "mrr": round(sum(r["rr"] for r in answerable) / len(answerable), 3),
    }
    by_lang: dict[str, list[dict]] = {}
    for r in answerable:
        by_lang.setdefault(r["lang"], []).append(r)
    summary["hit_by_question_lang"] = {
        lang: round(sum(r["hit"] for r in rs) / len(rs), 3) for lang, rs in sorted(by_lang.items())
    }
    if use_llm:
        summary["abstention_accuracy"] = round(sum(r["abstention_ok"] for r in rows) / len(rows), 3)
        cited = [r for r in rows if "citation_ok" in r]
        if cited:
            summary["citation_accuracy"] = round(sum(r["citation_ok"] for r in cited) / len(cited), 3)
    return {"summary": summary, "rows": rows}
