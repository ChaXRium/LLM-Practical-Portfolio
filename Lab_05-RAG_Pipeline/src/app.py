"""
University AI Assistant - Streamlit front-end for the RAG pipeline.

Run:  streamlit run src/app.py

Features beyond the lab baseline
  * upload any number of PDF / DOCX / TXT files at any time (duplicates detected by content hash)
  * persistent knowledge base with per-document chunk counts and delete buttons
  * dense vs hybrid (BM25 + vector) retrieval switch, adjustable top-k
  * optional restriction of a question to selected documents
  * streamed answers, rolling chat memory, and expandable source citations
  * friendly errors when Ollama or a model is unavailable
"""
import tempfile
from pathlib import Path

import streamlit as st

import config
import rag_core

st.set_page_config(page_title="University AI Assistant", page_icon="🎓", layout="centered")


@st.cache_resource(show_spinner=False)
def vectorstore():
    return rag_core.get_vectorstore()


st.title("🎓 University AI Assistant")
st.caption("Ask questions based on university documents - upload your own PDFs any time.")

problem = rag_core.check_ollama()
if problem:
    st.error(problem)
    st.stop()
vs = vectorstore()

# ------------------------------------------------------------------ sidebar: knowledge base
with st.sidebar:
    st.header("📚 Knowledge base")
    uploads = st.file_uploader("Upload documents", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    if uploads and st.button("Add to knowledge base", type="primary"):
        for up in uploads:
            with st.spinner(f"Processing {up.name}..."):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / up.name              # keep the original filename for citations
                    path.write_bytes(up.getbuffer())
                    try:
                        status, n = rag_core.ingest_file(vs, path)
                        (st.success if n else st.info)(f"{up.name}: {status} ({n} chunks)")
                    except Exception as e:  # noqa: BLE001
                        st.error(f"{up.name}: failed - {e}")

    sources = rag_core.list_sources(vs)
    if sources:
        st.subheader("Indexed documents")
        for name, n in sources.items():
            c1, c2 = st.columns([4, 1])
            c1.write(f"📄 {name}  \n<small>{n} chunks</small>", unsafe_allow_html=True)
            if c2.button("🗑", key=f"del_{name}", help=f"Remove {name}"):
                rag_core.delete_source(vs, name)
                st.rerun()
    else:
        st.info("No documents yet. Upload a file or run `python src/ingest.py`.")

    st.header("⚙️ Retrieval settings")
    mode = st.radio("Retrieval mode", ["dense", "hybrid"], captions=["Vector similarity (baseline)", "BM25 + vector, rank fusion"])
    k = st.slider("Chunks retrieved (top-k)", 1, 10, config.TOP_K)
    selected = st.multiselect("Limit to documents (optional)", list(sources))
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------ chat
st.session_state.setdefault("messages", [])
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(f"**{s['source']}**, page {s['page']}\n\n> {s['text']}")

if question := st.chat_input("Ask your university question..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not sources:
            reply, cites = "Please add at least one document first (sidebar).", []
            st.markdown(reply)
        else:
            try:
                with st.spinner("Searching documents..."):
                    docs = rag_core.retrieve(vs, question, k, mode, selected or None)
                history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
                reply = st.write_stream(rag_core.stream_answer(question, docs, history)) if docs else \
                    "I could not find this in the provided documents."
                if not docs:
                    st.markdown(reply)
                cites = [{"source": d.metadata["source"], "page": d.metadata["page"],
                          "text": d.page_content[:350].replace("\n", " ") + "..."} for d in docs]
                if cites:
                    with st.expander("Sources"):
                        for s in cites:
                            st.markdown(f"**{s['source']}**, page {s['page']}\n\n> {s['text']}")
            except Exception as e:  # noqa: BLE001
                reply, cites = f"Something went wrong while answering: {e}", []
                st.error(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply, "sources": cites})
