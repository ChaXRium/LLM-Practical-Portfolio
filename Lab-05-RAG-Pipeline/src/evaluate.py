"""
Compare dense (baseline) vs hybrid retrieval on a small evaluation set.

Metrics
  Hit@k   : fraction of answerable questions where a relevant chunk appears in the top-k
  MRR     : mean reciprocal rank of the first relevant chunk (0 if none in top-k)
  Latency : mean retrieval time (ms)
  --answers also generates answers and reports keyword-based answer correctness and
  abstention accuracy on unanswerable questions.

A chunk is 'relevant' if it comes from the expected source AND contains ALL expected keywords
(case-insensitive). Edit evaluation/eval_set.json to match your own documents.

Usage:
    python src/evaluate.py
    python src/evaluate.py --answers --k 3 5
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

import config
import rag_core

EVAL_FILE = config.BASE_DIR / "evaluation" / "eval_set.json"
ABSTAIN = "could not find"


def is_relevant(doc, item) -> bool:
    text = doc.page_content.lower()
    return doc.metadata["source"] == item["source"] and all(k.lower() in text for k in item["keywords"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--answers", action="store_true", help="also run the LLM (slower)")
    args = ap.parse_args()

    items = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    vs = rag_core.get_vectorstore()
    answerable = [i for i in items if i["answerable"]]
    rows = []
    for mode in ("dense", "hybrid"):
        for k in args.k:
            hits, rr, lat = [], [], []
            for it in answerable:
                t0 = time.perf_counter()
                docs = rag_core.retrieve(vs, it["question"], k, mode)
                lat.append((time.perf_counter() - t0) * 1000)
                rank = next((r for r, d in enumerate(docs, 1) if is_relevant(d, it)), None)
                hits.append(rank is not None)
                rr.append(1 / rank if rank else 0.0)
            row = {"mode": mode, "k": k, f"Hit@k": round(sum(hits) / len(hits), 3),
                   "MRR": round(sum(rr) / len(rr), 3), "retrieval ms": round(sum(lat) / len(lat), 1)}
            if args.answers:
                correct, abstain_ok, n_unans = [], [], 0
                for it in items:
                    out = rag_core.answer(vs, it["question"], k=k, mode=mode)
                    abstained = ABSTAIN in out["answer"].lower()
                    if it["answerable"]:
                        correct.append(all(kw.lower() in out["answer"].lower() for kw in it["keywords"]))
                    else:
                        abstain_ok.append(abstained)
                row["answer correctness"] = round(sum(correct) / max(len(correct), 1), 3)
                row["abstention accuracy"] = round(sum(abstain_ok) / max(len(abstain_ok), 1), 3) if abstain_ok else None
            rows.append(row)
            print(row)

    print("\n" + pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
