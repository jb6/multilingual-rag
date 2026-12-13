"""Answer generation with an LLM, grounded in retrieved passages.

The model must:
- answer only from the numbered passages,
- cite the passages it used as [1], [2]...,
- answer in the language of the question,
- say it doesn't know (found=false) when the passages don't contain the answer.

The output is a validated JSON object, so downstream code (API, evaluation)
never has to parse free text.
"""
from __future__ import annotations

import json
import os

from pydantic import BaseModel, Field, ValidationError

from .index import Hit

SYSTEM_PROMPT = """You answer questions using ONLY the numbered passages provided.
Rules:
- Answer in the same language as the question, even if the passages are in another language.
- Cite every passage you rely on with its number in square brackets, e.g. [2].
- If the passages do not contain the answer, set "found" to false and say briefly that the documents don't cover it. Never guess.
- Be concise: 1-4 sentences.
Return a JSON object: {"answer": string, "citations": [int], "found": boolean}"""


class Answer(BaseModel):
    answer: str
    citations: list[int] = Field(default_factory=list)
    found: bool = True


def format_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        title = f"{h.chunk.source} — {h.chunk.heading}" if h.chunk.heading else h.chunk.source
        blocks.append(f"[{i}] ({title})\n{h.chunk.text}")
    return "\n\n".join(blocks)


def llm_available() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def generate_answer(question: str, hits: list[Hit], model: str | None = None, client=None) -> Answer:
    if client is None:
        from openai import OpenAI

        client = OpenAI()
    model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Passages:\n{format_context(hits)}\n\nQuestion: {question}"},
        ],
    )
    raw = resp.choices[0].message.content or "{}"
    try:
        ans = Answer.model_validate(json.loads(raw))
    except (json.JSONDecodeError, ValidationError):
        return Answer(answer=raw.strip(), citations=[], found=False)
    # Drop citations that point outside the retrieved passages.
    ans.citations = sorted({c for c in ans.citations if 1 <= c <= len(hits)})
    return ans
