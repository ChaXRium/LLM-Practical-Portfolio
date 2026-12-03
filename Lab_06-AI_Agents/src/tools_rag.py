"""
Part C tool: search the university knowledge base built in Lab 05.
It uses retrieve() from Lab-05-RAG-Pipeline/rag_pipeline.py, so the agent and the
Streamlit app share the same ChromaDB.
"""
import sys
from pathlib import Path

from langchain_core.tools import tool

LAB5_DIR = Path(__file__).resolve().parents[2] / "Lab-05-RAG-Pipeline"
sys.path.insert(0, str(LAB5_DIR))


@tool
def search_university_knowledge(query: str) -> str:
    """Search the university handbook for programmes, modules, careers and general faculty information.
    Use for ANY question about courses or modules. Returns text with the source file and page."""
    try:
        from rag_pipeline import retrieve   # imported here so the other agent profiles work without Lab 5
        docs = retrieve(query, mode="hybrid_rerank", top_n=4)
    except Exception as e:
        return f"Knowledge base unavailable: {e}. Upload the handbook in the Lab 5 app first."

    if not docs:
        return "No relevant information found in the university documents."

    return "\n\n".join(
        f"Source: {d.metadata.get('filename', 'unknown')}, Page: {d.metadata.get('page', 0) + 1}\n{d.page_content}"
        for d in docs
    )
