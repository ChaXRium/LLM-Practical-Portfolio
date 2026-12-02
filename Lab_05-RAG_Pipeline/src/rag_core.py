"""
Core RAG logic shared by the CLI (rag_pipeline.py), the ingestion script (ingest.py),
the Streamlit app (app.py) and the evaluation script (evaluate.py).

Pipeline:  load -> split -> embed -> store (ChromaDB) -> retrieve -> prompt -> generate (Ollama)

Based on the LangChain / ChromaDB / Ollama documentation and the Lab 5 sheet.
Reciprocal Rank Fusion follows Cormack et al. (2009). Code written with AI assistance
(Claude, Anthropic) and then tested and adapted by me.
"""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Iterator

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

# --------------------------------------------------------------------------- loading
def file_hash(path: Path) -> str:
    """Content hash used to avoid ingesting the same file twice, even if it is renamed."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def load_file(path: Path) -> list[Document]:
    """Load one PDF / DOCX / TXT file into LangChain Documents (one per page for PDFs)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        docs = PyMuPDFLoader(str(path)).load()
    elif ext == ".docx":
        import docx  # python-docx
        d = docx.Document(str(path))
        text = "\n".join(p.text for p in d.paragraphs if p.text.strip())
        docs = [Document(page_content=text, metadata={"page": 0})]
    elif ext == ".txt":
        docs = [Document(page_content=path.read_text(encoding="utf-8", errors="ignore"), metadata={"page": 0})]
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    docs = [d for d in docs if d.page_content.strip()]      # skip blank / image-only pages
    for d in docs:
        d.metadata["source"] = path.name
        d.metadata["file_hash"] = file_hash(path)
        d.metadata["page"] = int(d.metadata.get("page", 0)) + (1 if ext == ".pdf" else 0)  # 1-based pages
    return docs


def split_documents(docs: list[Document], chunk_size: int = config.CHUNK_SIZE,
                    chunk_overlap: int = config.CHUNK_OVERLAP) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                                              separators=["\n\n", "\n", ". ", " ", ""])
    return splitter.split_documents(docs)

# --------------------------------------------------------------------------- vector store
def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_URL)


def get_vectorstore(persist_directory: Path | str = config.CHROMA_DIR,
                    collection_name: str = config.COLLECTION_NAME) -> Chroma:
    return Chroma(collection_name=collection_name, embedding_function=get_embeddings(),
                  persist_directory=str(persist_directory))


def ingest_file(vs: Chroma, path: Path, chunk_size: int = config.CHUNK_SIZE,
                chunk_overlap: int = config.CHUNK_OVERLAP) -> tuple[str, int]:
    """Ingest a single file. Returns (status, number_of_chunks_added)."""
    path = Path(path)
    fh = file_hash(path)
    if vs.get(where={"file_hash": fh}, limit=1)["ids"]:
        return "skipped (already ingested)", 0
    chunks = split_documents(load_file(path), chunk_size, chunk_overlap)
    if not chunks:
        return "skipped (no extractable text - scanned PDF?)", 0
    ids = [f"{fh}-{i}" for i in range(len(chunks))]
    for i in range(0, len(chunks), 64):                     # batch to keep memory/requests small
        vs.add_documents(chunks[i:i + 64], ids=ids[i:i + 64])
    return "ingested", len(chunks)


def list_sources(vs: Chroma) -> dict[str, int]:
    """{filename: number_of_chunks} for everything currently in the store."""
    counts: dict[str, int] = {}
    for m in vs.get(include=["metadatas"])["metadatas"]:
        counts[m["source"]] = counts.get(m["source"], 0) + 1
    return dict(sorted(counts.items()))


def delete_source(vs: Chroma, filename: str) -> None:
    ids = vs.get(where={"source": filename})["ids"]
    if ids:
        vs.delete(ids=ids)

# --------------------------------------------------------------------------- retrieval
_bm25_cache: dict = {}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())     # keeps module codes like cs303.3 intact


def _bm25_index(vs: Chroma):
    """Build (and cache until the collection size changes) a BM25 index over all stored chunks."""
    from rank_bm25 import BM25Okapi
    data = vs.get(include=["documents", "metadatas"])
    key = (len(data["ids"]), id(vs))
    if key not in _bm25_cache:
        _bm25_cache.clear()
        docs = [Document(page_content=t, metadata=m) for t, m in zip(data["documents"], data["metadatas"])]
        _bm25_cache[key] = (BM25Okapi([_tokenize(d.page_content) for d in docs]), docs)
    return _bm25_cache[key]


def retrieve(vs: Chroma, query: str, k: int = config.TOP_K, mode: str = "dense",
             sources: list[str] | None = None) -> list[Document]:
    """
    mode="dense"  : vector similarity only (the lab's baseline)
    mode="hybrid" : BM25 keyword search + vector search merged with Reciprocal Rank Fusion
    sources       : optionally restrict to specific filenames
    """
    flt = {"source": {"$in": sources}} if sources else None
    dense = vs.similarity_search(query, k=k * 3 if mode == "hybrid" else k, filter=flt)
    if mode == "dense":
        return dense[:k]
    if mode != "hybrid":
        raise ValueError("mode must be 'dense' or 'hybrid'")

    bm25, docs = _bm25_index(vs)
    scores = bm25.get_scores(_tokenize(query))
    order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    sparse = [docs[i] for i in order if scores[i] > 0 and (not sources or docs[i].metadata["source"] in sources)][:k * 3]

    fused: dict[str, tuple[float, Document]] = {}
    for ranking in (dense, sparse):
        for rank, d in enumerate(ranking):
            key = d.page_content
            score = 1.0 / (60 + rank + 1)                   # RRF constant 60 (Cormack et al., 2009)
            fused[key] = (fused.get(key, (0.0, d))[0] + score, d)
    return [d for _, d in sorted(fused.values(), key=lambda t: t[0], reverse=True)[:k]]

# --------------------------------------------------------------------------- generation
SYSTEM_PROMPT = (
    "You are a helpful university assistant. Answer the question using ONLY the context provided below. "
    "If the context does not contain the answer, say exactly: \"I could not find this in the provided documents.\" "
    "Do not use outside knowledge and do not guess. Be concise; use a list when the answer has several items. "
    "Mention the source file and page when it helps."
)


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(f"[Source: {d.metadata['source']}, page {d.metadata['page']}]\n{d.page_content}" for d in docs)


def build_messages(question: str, docs: list[Document], history: list[dict] | None = None) -> list[tuple[str, str]]:
    msgs = [("system", SYSTEM_PROMPT + "\n\nCONTEXT:\n" + format_context(docs))]
    for turn in (history or [])[-6:]:                       # short rolling chat history
        msgs.append((turn["role"], turn["content"]))
    msgs.append(("human", question))
    return msgs


def get_llm(temperature: float = 0.1) -> ChatOllama:
    return ChatOllama(model=config.LLM_MODEL, base_url=config.OLLAMA_URL, temperature=temperature)


def answer(vs: Chroma, question: str, k: int = config.TOP_K, mode: str = "dense",
           history: list[dict] | None = None, sources: list[str] | None = None) -> dict:
    """Non-streaming answer with timing, used by the CLI and the evaluation script."""
    t0 = time.perf_counter()
    docs = retrieve(vs, question, k, mode, sources)
    t_ret = time.perf_counter() - t0
    if not docs:
        return {"answer": "I could not find this in the provided documents.", "docs": [], "t_retrieve": t_ret, "t_total": t_ret}
    reply = get_llm().invoke(build_messages(question, docs, history)).content
    return {"answer": reply, "docs": docs, "t_retrieve": t_ret, "t_total": time.perf_counter() - t0}


def stream_answer(question: str, docs: list[Document], history: list[dict] | None = None) -> Iterator[str]:
    """Yield the answer token-by-token (used by the Streamlit chat)."""
    for chunk in get_llm().stream(build_messages(question, docs, history)):
        yield chunk.content


def check_ollama() -> str | None:
    """Return None if Ollama and both models are reachable, otherwise a human-readable problem description."""
    try:
        import ollama
        names = {m.model for m in ollama.Client(host=config.OLLAMA_URL).list().models}
    except Exception as e:  # noqa: BLE001 - we want a friendly message for any connection failure
        return f"Cannot reach Ollama at {config.OLLAMA_URL}. Is it running? ({e})"
    missing = [m for m in (config.LLM_MODEL, config.EMBED_MODEL) if m not in names and f"{m}:latest" not in names]
    return f"Missing Ollama model(s): {', '.join(missing)}. Run: ollama pull <model>" if missing else None
