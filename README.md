# Multilingual RAG

**An assistant that answers questions about a company's documents, in Hebrew, French and English.**

A language model has never read your company's documents, so it can invent an answer.  
This project finds the right passage first.  
Then the model answers only from it, shows its source, or says that the documents don't cover the question.

![Illustration: the user asks about paid leave, the passage is found in the employee handbook, and the model answers with its source](docs/example.jpg)

*Illustration with the sample documents.  
Today, the project runs as an API and a command line.*

## Architecture

![Architecture: documents are cut into chunks and indexed once; each question searches the index, and the model answers from four numbered passages](docs/architecture.svg)

**Stack:** Python, NumPy, scikit-learn, Pydantic, FastAPI, pytest.  
The language model and the embeddings use any OpenAI-compatible service.

## Technical decisions

| Problem | Solution |
| --- | --- |
| A whole document is too long, and only one part answers | The text is cut by title, 700 characters maximum, and each chunk keeps its title |
| A sentence can be cut in the middle | Each chunk repeats the last 100 characters of the previous one |
| The model can invent an answer | It receives only four numbered passages, must cite them, and returns `found: false` when the answer is absent |
| A document can carry a hidden order for the model | Passages are marked as data.<br>A passage that talks to the model is left out and reported.<br>The model has no tool: it can only write text |
| A failure can look like an answer | Every answer has a `status`.<br>No proof, invalid output or no connection: the answer is refused, and the reason is shown |
| The model can cite a passage that doesn't exist | The output is validated with Pydantic, and citations outside the four passages are removed |
| A question and its answer can be in different languages | Two methods with the same interface: `tfidf` compares letters, `openai` compares meaning |
| How to know if a change is better | 14 fixed questions, two of them without an answer, and the same metrics for every version |
| Tests must not need internet or a key | The baseline works offline, and the tests use a fake model |
| No database to install for a few thousand chunks | A NumPy matrix with cosine search, behind a small interface that pgvector or FAISS could replace |

## Evaluation

`eval/questions.jsonl` has 14 questions: 12 with an answer in the documents, and 2 without.  
Results of the offline baseline (`python cli.py eval`):

| Method | Right document in the first 4 | MRR | English | French | Hebrew |
| --- | --- | --- | --- | --- | --- |
| `tfidf` (groups of letters) | **9 of 12** (0.75) | 0.75 | 0.60 | 1.00 | 0.67 |

**The three misses have one cause:** the question and the document are in different languages.  
For example, "How many days of paid annual leave do employees get?" gives the right chunk a score of 0.387.  
The same question in Hebrew gives it exactly 0, because Hebrew and English share no letters.

This is the reference that multilingual embeddings must beat.  
Their results are not published here yet.  
To measure them: `python cli.py ingest --backend openai && python cli.py eval --llm`, which also gives citation and "not found" accuracy.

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

Shape of the response (illustrative values):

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

## Possible next steps

- Hybrid search (BM25 + dense) and a re-ranker
- Query translation as an alternative to multilingual embeddings
- LLM-as-judge for answer faithfulness
- pgvector storage and incremental ingestion

---

The sample documents describe a **fictional** company and were written for this demo.

Author: Joyce Bessis
