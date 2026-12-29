"""Command-line interface.

    python cli.py ingest --backend tfidf
    python cli.py ask "How many days can I work from home?"
    python cli.py eval --llm
"""
from __future__ import annotations

import argparse
import json
import sys

from rag.evaluate import evaluate, load_eval_set
from rag.generate import llm_available
from rag.index import VectorIndex
from rag.pipeline import ask, ingest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Multilingual RAG demo")
    p.add_argument("--index", default="index", help="index folder (default: index)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="chunk + embed documents into an index")
    pi.add_argument("--docs", default="data/docs")
    pi.add_argument("--backend", choices=["tfidf", "openai"], default="tfidf")
    pi.add_argument("--max-chars", type=int, default=700)
    pi.add_argument("--overlap", type=int, default=100)

    pa = sub.add_parser("ask", help="ask a question")
    pa.add_argument("question")
    pa.add_argument("-k", type=int, default=4)
    pa.add_argument("--json", action="store_true", help="print the raw JSON result")

    pe = sub.add_parser("eval", help="run the evaluation set")
    pe.add_argument("--set", default="eval/questions.jsonl")
    pe.add_argument("-k", type=int, default=4)
    pe.add_argument("--llm", action="store_true", help="also evaluate generated answers")
    pe.add_argument("--out", help="write the full report to this JSON file")

    args = p.parse_args(argv)

    if args.cmd == "ingest":
        index = ingest(args.docs, args.index, backend=args.backend, max_chars=args.max_chars, overlap=args.overlap)
        print(f"Indexed {len(index.chunks)} chunks with backend '{index.embedder.name}' -> {args.index}/")
        return 0

    index = VectorIndex.load(args.index)

    if args.cmd == "ask":
        res = ask(index, args.question, k=args.k)
        if args.json:
            print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
            return 0
        if res.answer:
            print(f"\n{res.answer.answer}\n")
            if res.answer.status != "ok":
                print(f"No answer is shown. Reason: {res.answer.status}")
            if res.answer.suspicious:
                print(f"Warning: passage {res.answer.suspicious} talks to the AI. It was left out. Check this document.")
        else:
            print("\n(No OPENAI_API_KEY set: showing retrieved passages only.)\n")
        for s in res.sources:
            mark = "*" if res.answer and s["n"] in res.answer.citations else " "
            print(f"{mark}[{s['n']}] {s['source']} — {s['heading']}  (score {s['score']})")
        return 0

    if args.cmd == "eval":
        if args.llm and not llm_available():
            print("--llm needs OPENAI_API_KEY", file=sys.stderr)
            return 1
        report = evaluate(index, load_eval_set(args.set), k=args.k, use_llm=args.llm)
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        misses = [r for r in report["rows"] if r.get("hit") is False]
        for r in misses:
            print(f"MISS [{r['lang']}] {r['question']}  expected={r['expected']}  got={r['retrieved']}")
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
