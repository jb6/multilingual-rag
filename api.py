"""FastAPI service.

    uvicorn api:app --reload
    curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
         -d '{"question": "Combien de jours de télétravail ?"}'
"""
from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag.index import VectorIndex
from rag.pipeline import ask

app = FastAPI(title="Multilingual RAG demo", version="1.0")


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    k: int = Field(default=4, ge=1, le=10)


@lru_cache(maxsize=1)
def get_index() -> VectorIndex:
    return VectorIndex.load(os.getenv("INDEX_DIR", "index"))


@app.get("/health")
def health() -> dict:
    idx = get_index()
    return {"status": "ok", "backend": idx.embedder.name, "chunks": len(idx.chunks)}


@app.post("/ask")
def ask_endpoint(req: AskRequest) -> dict:
    try:
        return ask(get_index(), req.question, k=req.k).to_dict()
    except (FileNotFoundError, ValueError):
        raise HTTPException(status_code=503, detail="Index not built. Run: python cli.py ingest")
