# Lab 05 - RAG Architecture

## Laboratory Session
Lab 05: Retrieval-Augmented Generation with LangChain, ChromaDB, Ollama and Streamlit.

## Objective
To build an assistant that answers questions from university PDFs instead of from the LLM's own memory. The lab task was to make the app read several PDFs and let users upload their own. I started from the files provided in the lab, tested them on the NSBM Computing Awards Handbook, and then added hybrid retrieval (vector + BM25 keyword search) and a small evaluation to see whether it retrieves better than the basic version.

**Hardware note:** Windows laptop with an NVIDIA RTX 5060 Laptop GPU. All models run locally through Ollama: `llama3.2:3b` (answers) and `qwen3-embedding:0.6b` (embeddings). The reranker is `cross-encoder/ms-marco-MiniLM-L-6-v2`.

## Files
| File | Source | What it does |
|---|---|---|
| `ingest.py` | Provided by the lecturer, **not changed** | Saves an uploaded PDF, splits it into 1000-character chunks (150 overlap), embeds them and stores them in ChromaDB. Duplicate PDFs are detected with a file hash. |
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
Python 3.12 virtual environment, the two Ollama models, ChromaDB as the vector database.

![Ollama models](screenshots/01-ollama-list.png)
![Project folder](screenshots/02-project-folder.png)

### 2. Upload and index the handbook
Uploaded the handbook through the app. It was split into 39 chunks.

![Indexing](screenshots/03-indexing.png)

### 3. Ask questions
![Answer with sources](screenshots/04-answer-with-sources.png)

### 4. Upload a second PDF (lab task)
Uploaded the Lab 5 lab sheet as a second PDF (the sidebar then shows 2 stored files) and asked which embedding model the lab uses. The answer, "Qwen3 Embedding 0.6B", is correct and the sources point to pages of the lab sheet.

![Second PDF](screenshots/05-second-pdf.png)

### 5. Hybrid retrieval and evaluation (my extension)
The same question in each retrieval mode, and the output of `evaluate.py`.

![rerank](screenshots/07a-mode-rerank.png)
![basic](screenshots/07b-mode-basic.png)
![hybrid](screenshots/07c-mode-hybrid.png)
![hybrid_rerank](screenshots/07d-mode-hybrid-rerank.png)
![Evaluation](screenshots/08-evaluation.png)
![A failure](screenshots/09-failure-example.png)

### About the test questions
The 14 answerable questions come from the handbook (module codes, careers, programme lengths, partner universities, contact details). Some are deliberately harder:
- The same module can be core in one degree and elective in another (for example `CS306.3`, `BS401.3`), and the table chunks do not contain the degree name.
- `IS202.3` has two different names in the Management Information Systems table.
- "Which degrees offer Cryptography?" needs information from more than one chunk.

The 4 unanswerable questions (tuition fees, semester dates, pass mark, scholarships) have no answer in the handbook, so the model should say so instead of making something up. A chunk counts as "relevant" if it contains all the keywords listed for that question. An answer counts as "correct" if it contains all the expected keywords.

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
PDFs are not uploaded to GitHub, so upload the handbook in the app.

## Results and Evidence

### Five questions asked in the app, in all four modes
I graded these answers by hand against the handbook.

| Question | rerank | basic | hybrid | hybrid_rerank |
|---|---|---|---|---|
| 1. Which Computer Science module covers Computational Theory? (CS303.3) | correct | correct | correct, but says "Year 02" (it is Year 3) | correct |
| 2. Faculty phone number and email? | correct | correct | correct | correct |
| 3. Is Business Policy and Strategy core or elective in Software Engineering? (true answer: **core**) | wrong (elective) | wrong (cannot determine) | wrong (elective) | wrong (elective) |
| 4. Tuition fees for the BSc (Hons) in Computer Science? (not in the handbook) | refused | refused | refused | refused |
| 5. Year 1 modules of Computer Science? | wrong | correct | right list mixed with a Multimedia list, ends "unclear" | wrong |
| **Correct** | 3 / 5 | 4 / 5 | 3 / 5 + 1 partial | 3 / 5 |

### Evaluation with `evaluate.py --answers`
14 answerable questions and 4 unanswerable questions.

| Mode | Hit@3 | Hit@5 | MRR | Retrieval time (ms) | Answers correct | Abstained correctly |
|---|---|---|---|---|---|---|
| basic | 0.93 | 1.00 | 0.74 | 341 | 13 / 14 | 4 / 4 |
| rerank | 0.93 | 1.00 | 0.82 | 469 | 11 / 14 | 4 / 4 |
| hybrid | 0.86 | 0.93 | 0.69 | 313 | 11 / 14 | 4 / 4 |
| hybrid_rerank | 0.93 | 1.00 | 0.82 | 464 | 11 / 14 | 4 / 4 |

### Second PDF
Question: "Which embedding model is used in the RAG lab?" Answer: "Qwen3 Embedding 0.6B" (Lab_sheet_5.pdf, page 2). Correct.

## Observations
**Setup and upload.** The handbook was indexed as 39 chunks and a second PDF could be added at any time. The question about the lab sheet was answered correctly with the right page, so the multi-PDF upload task works.

**Retrieval.** In every mode the relevant chunk was almost always in the top 5 (Hit@5 1.00, and 0.93 for hybrid). Reranking moved the relevant chunk higher (MRR 0.74 to 0.82) but cost about 130-150 ms more per question. Hybrid retrieval was the weakest (Hit@3 0.86, MRR 0.69), which is the opposite of what I expected from adding BM25. I did not test why. A possible reason is that the handbook repeats the same module codes and words across five degrees, so keyword matches point to many similar chunks. The times come from one run, and `basic` ran first, which probably explains why it looks slower than `hybrid`.

**Answers.** `basic` gave the most correct answers (13 of 14), and the three other modes gave 11 of 14, even though `rerank` and `hybrid_rerank` had the same Hit@3 as `basic`. So a better ranking did not give better answers here. In my five questions the reranked modes found the right page but the answer was still wrong, which suggests the problem is the language model getting confused by similar chunks from different degrees (probably) rather than missing the information. All four modes refused all four unanswerable questions, so the "say it is unavailable" rule in the prompt works well.

**Why the failures happen.**
- *Years and tables:* the PDF text for a table page has the "YEAR 01 / YEAR 02" labels together at the top, while the tables follow in a different order. The chunk that contains the label "YEAR 01" actually holds the Year 2 table, and the real Year 1 table is in a chunk with no year label. That is why `rerank` and `hybrid_rerank` listed Year 2 modules as Year 1 (confidently wrong). I think the reranker prefers the chunk containing the words "YEAR 01", but I did not prove it.
- *Same module in several degrees:* Business Policy and Strategy is core in Software Engineering but an elective in other degrees. `rerank` retrieved the Software Engineering page and cited it, yet still answered "elective". `hybrid` never retrieved that page.
- The chunks do not contain the degree name, because it is on the previous page.

**Caveat on the automatic answer check.** It only looks for keywords. For question 3 (Business Policy and Strategy) the expected word is "core", but the wrong answers also contain that word ("no information indicates it is a core module"), so all four modes passed that question automatically although my own grading says they were wrong. The true number of correct answers is therefore lower than 13 and 11, at least by one in every mode. I did not check the other questions one by one.

**Ideas I did not test.** Splitting the handbook by degree and year so every chunk carries its degree name and year, and using a larger language model.

**Limits.** 14 test questions, one run, one main document, keyword-based checking, a 3B model.

## Learning Outcomes
- The steps of a RAG pipeline: load, chunk, embed, store, retrieve, generate.
- Using local models with Ollama, LangChain and ChromaDB.
- A Streamlit app with multiple file upload, and how a file hash stops duplicates.
- What a reranker does and how it differs from vector search.
- How keyword search and vector search can be combined with rank fusion, and that it does not always help.
- Measuring retrieval with Hit@k and MRR, and why a simple keyword check on answers can be wrong.
- That poor PDF text extraction and similar content in several places can break a RAG system even when retrieval looks good, and that the model must be able to say "not in the documents".

## References
- Lewis, P. et al. (2020) 'Retrieval-augmented generation for knowledge-intensive NLP tasks', *NeurIPS*.
- Robertson, S. and Zaragoza, H. (2009) 'The probabilistic relevance framework: BM25 and beyond', *Foundations and Trends in Information Retrieval*, 3(4).
- Cormack, G., Clarke, C. and Buettcher, S. (2009) 'Reciprocal rank fusion outperforms Condorcet and individual rank learning methods', *SIGIR '09*.
- Lab 5 starting files (`ingest.py`, `rag_pipeline.py`, `app.py`) provided by the module lecturer. NSBM Faculty of Computing, *UGC Computing Awards Handbook* (test document).
- Parts of my additions were written with help from an AI assistant (Claude, Anthropic). I ran, tested and changed the code myself.
