# Lab 05 - RAG Architecture

## Laboratory Session
Lab 05: Retrieval-Augmented Generation with LangChain, ChromaDB, Ollama and Streamlit.

## Objective
To build an assistant that answers questions from university PDFs instead of from the LLM's own memory. The lab task was to make the app read several PDFs and let users upload their own. I started from the files provided in the lab, tested them on the NSBM Computing Awards Handbook, and then added hybrid retrieval (vector + BM25 keyword search) and a small evaluation to see whether it retrieves better than the basic version.

**Hardware note:** (your laptop specs. Everything runs locally through Ollama.)

## Files
| File | Source | What it does |
|---|---|---|
| `ingest.py` | Provided by the lecturer, **not changed** | Saves an uploaded PDF, splits it into 1000-character chunks (150 overlap), embeds them with `qwen3-embedding:0.6b` and stores them in ChromaDB. Duplicate PDFs are detected with a file hash. |
| `rag_pipeline.py` | Lecturer's file, **extended by me** | Vector search, reranking with a cross-encoder, and a grounded prompt that cites sources. I added BM25 keyword search, rank fusion, four retrieval modes and removal of duplicate chunks. |
| `app.py` | Lecturer's file, **small change by me** | Streamlit app with multi-file PDF upload and chat. I added a sidebar option to choose the retrieval mode. |
| `evaluate.py` | **Mine** | Compares the four retrieval modes. |
| `eval_set.json` | **Mine** | 14 questions with answers in the handbook and 4 that are not in it. |

The lecturer's original files are in the first commit of this folder, so the git history shows exactly what I changed.

### The four retrieval modes
| Mode | How it works |
|---|---|
| `basic` | Top 3 chunks by vector similarity (the basic RAG of the lab sheet) |
| `rerank` | Top 10 by vector similarity, reordered by the cross-encoder, best 3 kept (the lecturer's version) |
| `hybrid` | Top 10 vector results and top 10 BM25 results merged with Reciprocal Rank Fusion |
| `hybrid_rerank` | `hybrid`, then the cross-encoder reranks the merged list |

BM25 matches exact words (useful for module codes like `CS303.3`), while vector search matches meaning. Rank fusion combines the two lists without needing to compare their scores.

## Tasks and Implementation

### 1. Set up the environment
Python 3.12 virtual environment, `llama3.2:3b` and `qwen3-embedding:0.6b` from Ollama, ChromaDB as the vector database.

![Ollama models](screenshots/01-ollama-list.png)
![Project folder](screenshots/02-project-folder.png)

### 2. Upload and index the handbook
Uploaded the handbook through the app. The app reports how many chunks were created.

![Indexing](screenshots/03-indexing.png)

### 3. Ask questions
![Answer with sources](screenshots/04-answer-with-sources.png)

### 4. Upload more PDFs (lab task)
Uploaded a second PDF and asked a question about it.

![Second PDF](screenshots/05-upload-second-pdf.png)
![Question about it](screenshots/06-question-second-pdf.png)

### 5. Hybrid retrieval and evaluation (my extension)
The same question in different retrieval modes, and the output of `evaluate.py`.

![Modes compared](screenshots/07-modes-compared.png)
![Evaluation](screenshots/08-evaluation.png)
![A failure](screenshots/09-failure-example.png)

### About the test questions
The 14 answerable questions come from the handbook (module codes, careers, programme lengths, partner universities, contact details). Some are deliberately harder:
- The same module can be core in one degree and elective in another (for example `CS306.3`, `BS401.3`), and the table chunks do not contain the degree name.
- `IS202.3` has two different names in the Management Information Systems table.
- "Which degrees offer Cryptography?" needs information from more than one chunk.

The 4 unanswerable questions (tuition fees, semester dates, pass mark, scholarships) have no answer in the handbook, so the model should say so instead of making something up. A chunk counts as "relevant" if it contains all the keywords listed for that question.

### How to run
```
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b

streamlit run app.py          # upload the PDF(s) in the sidebar, then ask questions
python evaluate.py            # compare retrieval modes
python evaluate.py --answers  # also check answers (slower)
```
PDFs are not uploaded to GitHub, so put the handbook in `data/` or upload it in the app.

## Results and Evidence

Questions I asked in the app:

| Question | Mode | Answer (short) | Correct? | Source shown |
|---|---|---|---|---|
| | | | | |

Output of `python evaluate.py --answers`:

| Mode | Hit@3 | Hit@5 | MRR | Retrieval ms | Answers correct | Abstained correctly |
|---|---|---|---|---|---|---|
| basic | | | | | | |
| rerank | | | | | | |
| hybrid | | | | | | |
| hybrid_rerank | | | | | | |

## Observations


## Learning Outcomes
- The steps of a RAG pipeline: load, chunk, embed, store, retrieve, generate.
- Using local models with Ollama, LangChain and ChromaDB.
- A Streamlit app with multiple file upload, and how a file hash stops duplicates.
- What a reranker does and how it differs from vector search.
- How keyword search and vector search complement each other, and how rank fusion combines them.
- Measuring retrieval with Hit@k and MRR.
- Why retrieval quality limits answer quality, and why the model must be able to say "not in the documents".

## References
- Lewis, P. et al. (2020) 'Retrieval-augmented generation for knowledge-intensive NLP tasks', *NeurIPS*.
- Robertson, S. and Zaragoza, H. (2009) 'The probabilistic relevance framework: BM25 and beyond', *Foundations and Trends in Information Retrieval*, 3(4).
- Cormack, G., Clarke, C. and Buettcher, S. (2009) 'Reciprocal rank fusion outperforms Condorcet and individual rank learning methods', *SIGIR '09*.
- Lab 5 starting files (`ingest.py`, `rag_pipeline.py`, `app.py`) provided by the module lecturer. NSBM Faculty of Computing, *UGC Computing Awards Handbook* (test document).
- Parts of my additions were written with help from an AI assistant (Claude, Anthropic). I ran, tested and changed the code myself.
