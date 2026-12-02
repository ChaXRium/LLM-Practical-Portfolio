# Lab 05 - RAG Architecture

## Laboratory Session
Lab 05: Retrieval-Augmented Generation with LangChain, ChromaDB, Ollama and Streamlit.

## Objective
To build an assistant that answers questions from university PDFs instead of from the LLM's memory. The lab task was to change the app so it reads several PDFs and lets users upload their own. As the group-activity extension I also added hybrid retrieval (BM25 + vector search) and compared it with the basic vector-only version.

Code is in [src/](src/):
| File | Purpose |
|---|---|
| `config.py` | Models, chunk size, top-k |
| `rag_core.py` | Loading, chunking, embedding, retrieval, prompt, answer |
| `ingest.py` | Loads all files in `data/` into ChromaDB |
| `rag_pipeline.py` | Command-line chat |
| `app.py` | Streamlit app with PDF upload |
| `evaluate.py` | Compares dense and hybrid retrieval |

**Hardware note:** (write your laptop specs; everything runs locally through Ollama.)

## Tasks and Implementation

### 1. Environment
Python 3.12 virtual environment, `llama3.2:3b` (LLM) and `qwen3-embedding:0.6b` (embeddings) from Ollama, ChromaDB as the vector store.

![Ollama models](screenshots/01-ollama-list.png)

### 2. Ingest the documents
PDFs are split into chunks of 1000 characters with 150 overlap and stored in ChromaDB. Files that were already ingested are skipped.

![Ingest](screenshots/02-ingest.png)

### 3. Basic RAG pipeline
![CLI question](screenshots/03-cli-question.png)

### 4. Streamlit app (lab task)
The app reads many PDFs, lets the user upload new ones from the sidebar, shows the sources for each answer and can limit questions to chosen documents.

![App answer](screenshots/04-app-answer-with-sources.png)
![Upload a PDF](screenshots/05-upload-pdf.png)
![Question about uploaded PDF](screenshots/06-uploaded-pdf-answer.png)

### 5. Hybrid retrieval and evaluation (extension)
BM25 finds exact words such as module codes; vector search finds similar meaning; the two rankings are merged with Reciprocal Rank Fusion. `evaluate.py` measures Hit@k, MRR and retrieval time for both.

![Dense vs hybrid](screenshots/07-dense-vs-hybrid.png)
![Evaluation](screenshots/08-evaluation.png)

### How to run
```
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b

# put PDFs in the data/ folder
python src/ingest.py
python src/rag_pipeline.py --mode hybrid
streamlit run src/app.py
python src/evaluate.py
```
(PDFs are not uploaded to GitHub.)

## Results and Evidence
| Question | Answer (short) | Correct? | Source shown |
|---|---|---|---|
| | | | |

| Mode | k | Hit@k | MRR | Retrieval time (ms) |
|---|---|---|---|---|
| dense | 3 | | | |
| hybrid | 3 | | | |
| dense | 5 | | | |
| hybrid | 5 | | | |

## Observations


## Learning Outcomes
- The steps of a RAG pipeline: load, chunk, embed, store, retrieve, generate.
- Using local models with Ollama, LangChain and ChromaDB.
- Building a Streamlit app with file upload.
- Why retrieval quality limits answer quality, and how keyword and vector search help each other.
- Writing a prompt that makes the model say when it does not know.
- Measuring retrieval with Hit@k and MRR.

## References
- Lewis, P. et al. (2020) 'Retrieval-augmented generation for knowledge-intensive NLP tasks', *NeurIPS*.
- Robertson, S. and Zaragoza, H. (2009) 'The probabilistic relevance framework: BM25 and beyond', *Foundations and Trends in Information Retrieval*, 3(4).
- Cormack, G., Clarke, C. and Buettcher, S. (2009) 'Reciprocal rank fusion outperforms Condorcet and individual rank learning methods', *SIGIR '09*.
- LangChain, ChromaDB, Ollama and Streamlit documentation.
- Parts of the code were written with help from an AI assistant (Claude, Anthropic). I ran, tested and changed the code myself.
