"""
Batch-ingest every PDF / DOCX / TXT file in ../data into the persistent ChromaDB store.

Usage:
    python src/ingest.py                 # ingest ./data (already-ingested files are skipped)
    python src/ingest.py --reset         # wipe the vector store first
    python src/ingest.py --dir some/dir  # ingest a different folder
"""
import argparse
import shutil
import sys
from pathlib import Path

import config
import rag_core


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=config.DATA_DIR)
    ap.add_argument("--reset", action="store_true", help="delete the existing vector store first")
    ap.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE)
    ap.add_argument("--chunk-overlap", type=int, default=config.CHUNK_OVERLAP)
    args = ap.parse_args()

    problem = rag_core.check_ollama()
    if problem:
        print("ERROR:", problem)
        return 1
    if args.reset and config.CHROMA_DIR.exists():
        shutil.rmtree(config.CHROMA_DIR)
        print("Vector store reset.")

    files = sorted(p for p in args.dir.glob("*") if p.suffix.lower() in config.SUPPORTED_EXTENSIONS)
    if not files:
        print(f"No supported files found in {args.dir} - add PDFs and re-run.")
        return 1

    vs = rag_core.get_vectorstore()
    for path in files:
        try:
            status, n = rag_core.ingest_file(vs, path, args.chunk_size, args.chunk_overlap)
            print(f"  {path.name:45s} {status} ({n} chunks)")
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the whole batch
            print(f"  {path.name:45s} FAILED: {e}")
    print("\nStore now contains:", rag_core.list_sources(vs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
