"""Central configuration for the RAG pipeline (change values here, not in the code)."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"            # put PDFs / DOCX / TXT files here for batch ingestion
CHROMA_DIR = BASE_DIR / "chroma_db"     # persistent vector store (git-ignored)
COLLECTION_NAME = "university_docs"

LLM_MODEL = "llama3.2:3b"               # generation model served by Ollama
EMBED_MODEL = "qwen3-embedding:0.6b"    # embedding model served by Ollama
OLLAMA_URL = "http://localhost:11434"

CHUNK_SIZE = 1000                       # characters per chunk
CHUNK_OVERLAP = 150                     # overlap keeps sentences that straddle a boundary retrievable
TOP_K = 4                               # chunks passed to the LLM
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
