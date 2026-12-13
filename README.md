# Multilingual RAG — Hebrew · French · English

A small, end-to-end **retrieval-augmented generation (RAG)** system that answers questions over company documents written in three languages, with **cited sources**, **structured JSON output**, a **FastAPI** endpoint and an **evaluation harness**.

The interesting part is multilingual: a question asked in Hebrew can be answered from an English document, and the evaluation measures exactly how well that works.

```
documents (.md/.txt/.pdf) ──► heading-aware chunking ──► embeddings ──► vector index
                                                                            │
question ──► embed ──► top-k cosine search ──► numbered passages ──► LLM ──► {answer, citations, found}
```

## Features

- **Ingestion** of Markdown, text and PDF files
- **Heading-aware chunking** with size limit and overlap; every chunk keeps its section title
- **Two embedding backends**
  - `openai` — dense multilingual embeddings (`text-embedding-3-small`), cross-lingual retrieval
  - `tfidf` — offline character n-gram baseline, no API key needed (used in tests)
- **Grounded generation**: the model answers only from the retrieved passages, cites them as `[1]`, `[2]`, answers in the question's language, and returns `found: false` instead of guessing
- **Validated JSON output** (Pydantic); invalid citations are filtered out
- **Evaluation**: hit@k, MRR, per-language retrieval accuracy, citation accuracy, abstention accuracy on unanswerable questions
- **FastAPI** service (`/ask`, `/health`) and a CLI
- **Tests** with a fake LLM client, so the suite runs offline

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Offline: build the index with the TF-IDF baseline and query it
python cli.py ingest --backend tfidf
python cli.py ask "Combien de jours par semaine peut-on télétravailler ?"
python cli.py eval

# With an API key: dense embeddings + generated answers
cp .env.example .env   # add your key, then: export $(cat .env | xargs)
python cli.py ingest --backend openai
python cli.py ask "מה עושים אם המחשב הנייד נגנב?"
python cli.py eval --llm --out eval/report.json
```

Any OpenAI-compatible endpoint works: set `OPENAI_BASE_URL`, `LLM_MODEL` and `EMBEDDING_MODEL` (for example to use Gemini through its OpenAI-compatible API).

### API

```bash
uvicorn api:app --reload
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How do I report a phishing email?"}'
```

Example response (shape):

```json
{
  "question": "How do I report a phishing email?",
  "answer": {
    "answer": "Report it immediately to the security team at security@meridian.example, and don't delete the message before reporting [1].",
    "citations": [1],
    "found": true
  },
  "sources": [
    {"n": 1, "source": "security_policy_he.md", "heading": "דיווח על אירוע אבטחה", "score": 0.61, "text": "..."}
  ]
}
```

## Evaluation

`eval/questions.jsonl` holds 14 questions: same-language, **cross-lingual** (e.g. English question → Hebrew source) and **unanswerable** ones (the system should say it doesn't know).

Results with the offline TF-IDF baseline (`python cli.py eval`):

| Backend | hit@4 | MRR | EN questions | FR questions | HE questions |
|---|---|---|---|---|---|
| TF-IDF (char n-grams) | 0.75 | 0.75 | 0.60 | 1.00 | 0.67 |

All misses are cross-lingual questions: character n-grams can only match text in the same language. This is the baseline that dense multilingual embeddings are measured against. Run `python cli.py ingest --backend openai && python cli.py eval --llm` to get the dense-embedding numbers, plus citation and abstention accuracy.

## Project structure

```
rag/
  loaders.py     load .md / .txt / .pdf
  chunking.py    heading-aware chunking with overlap
  embeddings.py  OpenAI and TF-IDF embedders
  index.py       NumPy vector index with cosine search, save/load
  generate.py    grounded prompt, JSON answer, citation filtering
  pipeline.py    ingest() and ask()
  evaluate.py    retrieval and answer metrics
cli.py           ingest / ask / eval
api.py           FastAPI service
data/docs/       sample documents (EN, FR, HE)
eval/            evaluation questions
tests/           pytest suite (runs offline)
```

## Design notes

- **Why a NumPy index?** For a few thousand chunks, an in-memory matrix with cosine similarity is fast and needs no infrastructure. `VectorIndex` has a small interface (`build`, `search`, `save`, `load`) that could be backed by pgvector or FAISS without changing the pipeline.
- **Why keep headings in chunks?** Policy documents are organized by topic; prepending the section title to each chunk improves retrieval for short questions.
- **Why measure abstention?** In production, a confident wrong answer costs more than "the documents don't cover this." Unanswerable questions in the eval set check that the system refuses to guess.

## Possible next steps

- Hybrid search (BM25 + dense) and a re-ranker
- Query translation as an alternative to multilingual embeddings
- LLM-as-judge for answer faithfulness
- pgvector storage and incremental ingestion

---

The sample documents describe a **fictional** company and were written for this demo.

Author: Joyce Bessis
