"""
Command-line chat over the ingested documents (the 'rag_pipeline.py' of the lab sheet).

Usage:
    python src/rag_pipeline.py                 # baseline: dense retrieval
    python src/rag_pipeline.py --mode hybrid   # BM25 + vector with rank fusion
Type 'exit' to quit.
"""
import argparse
import sys

import config
import rag_core


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dense", "hybrid"], default="dense")
    ap.add_argument("--k", type=int, default=config.TOP_K)
    args = ap.parse_args()

    problem = rag_core.check_ollama()
    if problem:
        print("ERROR:", problem)
        return 1
    vs = rag_core.get_vectorstore()
    if not rag_core.list_sources(vs):
        print("The vector store is empty. Run: python src/ingest.py")
        return 1

    print(f"RAG ready | LLM={config.LLM_MODEL} | embeddings={config.EMBED_MODEL} | mode={args.mode} | k={args.k}")
    history: list[dict] = []
    while True:
        try:
            q = input("\nAsk a university question (or exit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        try:
            out = rag_core.answer(vs, q, k=args.k, mode=args.mode, history=history)
        except Exception as e:  # noqa: BLE001
            print("Error while answering:", e)
            continue
        print("\nAnswer:", out["answer"])
        print("\nSources:", "; ".join(sorted({f"{d.metadata['source']} p.{d.metadata['page']}" for d in out["docs"]})))
        print(f"(retrieval {out['t_retrieve']*1000:.0f} ms, total {out['t_total']:.1f} s)")
        history += [{"role": "human", "content": q}, {"role": "ai", "content": out["answer"]}]
    return 0


if __name__ == "__main__":
    sys.exit(main())
