import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rag.chunking import chunk_documents
from rag.evaluate import evaluate, load_eval_set
from rag.index import VectorIndex
from rag.loaders import Document, load_folder
from rag.pipeline import ask, ingest

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "docs"


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    folder = tmp_path_factory.mktemp("index")
    ingest(DOCS, folder, backend="tfidf")
    return VectorIndex.load(folder)


class FakeLLM:
    """Stands in for the OpenAI client: returns a fixed JSON answer."""

    def __init__(self, payload: dict):
        content = json.dumps(payload)
        msg = SimpleNamespace(content=content)
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=msg)]))
        )


def test_chunks_keep_headings_and_size():
    chunks = chunk_documents(load_folder(DOCS), max_chars=400, overlap=50)
    assert all(len(c.text) <= 400 for c in chunks)
    assert any(c.heading == "Annual leave" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_long_paragraph_is_split():
    doc = Document(source="x.md", text="# T\n\n" + "word " * 500)
    chunks = chunk_documents([doc], max_chars=300, overlap=30)
    assert len(chunks) > 1 and all(len(c.text) <= 300 for c in chunks)


@pytest.mark.parametrize(
    "question,expected",
    [
        ("How many days of paid annual leave?", "employee_handbook_en.md"),
        ("Combien de jours de télétravail par semaine ?", "politique_teletravail_fr.md"),
        ("כמה תווים צריכה להכיל סיסמה?", "security_policy_he.md"),
    ],
)
def test_same_language_retrieval(index, question, expected):
    assert index.search(question, k=1)[0].chunk.source == expected


def test_save_load_roundtrip(index, tmp_path):
    index.save(tmp_path)
    again = VectorIndex.load(tmp_path)
    q = "parental leave"
    assert again.search(q, 1)[0].chunk.id == index.search(q, 1)[0].chunk.id


def test_answer_citations_are_filtered(index):
    llm = FakeLLM({"answer": "18 days [1].", "citations": [1, 99], "found": True})
    res = ask(index, "How many days of annual leave?", k=3, client=llm)
    assert res.answer.found and res.answer.citations == [1]


def test_bad_llm_output_is_handled(index):
    llm = FakeLLM({"unexpected": True, "citations": "nope"})
    res = ask(index, "anything", client=llm)
    assert res.answer.found is False


def test_eval_runs(index):
    report = evaluate(index, load_eval_set(ROOT / "eval" / "questions.jsonl"), k=4)
    s = report["summary"]
    assert s["n_questions"] == 14 and 0 <= s["hit@4"] <= 1
    assert s["hit_by_question_lang"]["he"] > 0


def test_api(index, monkeypatch):
    import api

    monkeypatch.setattr(api, "get_index", lambda: index)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = TestClient(api.app)
    assert client.get("/health").json()["backend"] == "tfidf"
    body = client.post("/ask", json={"question": "Quelle est l'indemnité de télétravail ?"}).json()
    assert body["sources"][0]["source"] == "politique_teletravail_fr.md"
    assert client.post("/ask", json={"question": ""}).status_code == 422
