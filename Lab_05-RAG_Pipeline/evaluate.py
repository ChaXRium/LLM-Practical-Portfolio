"""
Compare the four retrieval modes on the questions in eval_set.json.

A retrieved chunk counts as relevant if it contains ALL the words in "keywords".

Hit@3 / Hit@5 : was a relevant chunk in the top 3 / top 5?
MRR           : 1 / rank of the first relevant chunk (0 if none in the top 5)
Retrieval ms  : average time for retrieval only

Run with --answers to also generate answers (slow) and check
  - answer correctness: the answer contains all "answer_keywords"
  - abstention: for questions the handbook cannot answer, the model says so

Usage:
    python evaluate.py
    python evaluate.py --answers
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from rag_pipeline import retrieve, ask_university

MODES = ["basic", "rerank", "hybrid", "hybrid_rerank"]
ABSTAIN_PHRASES = [
    "unavailable", "not available", "does not contain", "not contain", "no information",
    "cannot find", "not provided", "not mentioned", "do not have", "don't have",
    "not specified", "not stated", "does not mention", "does not provide",
]

parser = argparse.ArgumentParser()
parser.add_argument("--answers", action="store_true", help="also generate and check answers")
args = parser.parse_args()

questions = json.loads(Path(__file__).with_name("eval_set.json").read_text(encoding="utf-8"))
answerable = [q for q in questions if q["answerable"]]
unanswerable = [q for q in questions if not q["answerable"]]

rows = []
for mode in MODES:
    hit3, hit5, rr, times = [], [], [], []

    for q in answerable:
        start = time.perf_counter()
        docs = retrieve(q["question"], mode, top_n=5)
        times.append((time.perf_counter() - start) * 1000)

        rank = None
        for i, doc in enumerate(docs, start=1):
            if all(k.lower() in doc.page_content.lower() for k in q["keywords"]):
                rank = i
                break

        hit3.append(rank is not None and rank <= 3)
        hit5.append(rank is not None)
        rr.append(1 / rank if rank else 0)

    row = {
        "mode": mode,
        "Hit@3": round(sum(hit3) / len(hit3), 2),
        "Hit@5": round(sum(hit5) / len(hit5), 2),
        "MRR": round(sum(rr) / len(rr), 2),
        "retrieval ms": round(sum(times) / len(times)),
    }

    if args.answers:
        correct = 0
        for q in answerable:
            answer = ask_university(q["question"], mode)["answer"].lower()
            correct += all(k.lower() in answer for k in q["answer_keywords"])

        abstained = 0
        for q in unanswerable:
            answer = ask_university(q["question"], mode)["answer"].lower()
            abstained += any(p in answer for p in ABSTAIN_PHRASES)

        row["answer correct"] = f"{correct}/{len(answerable)}"
        row["abstained"] = f"{abstained}/{len(unanswerable)}"

    rows.append(row)
    print(row)

print()
print(pd.DataFrame(rows).to_string(index=False))
