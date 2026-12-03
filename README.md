# LLM Practical Portfolio

**Module:** PUSL3205 – Large Language Models and Generative AI  
**Student:** Charith M. Rajapaksha  
**Student ID:** 10967064

## About this portfolio

This repository contains my practical work for PUSL3205. The six labs follow different stages of working with language technologies, starting with traditional machine learning and moving through Transformers, fine-tuning, retrieval-augmented generation (RAG), and tool-using AI agents.

Each lab folder contains its own README with the objective, implementation notes, results, observations and learning outcomes, together with the relevant notebooks, source code, datasets or screenshots where applicable.

## Lab contents

| Lab | Topic | Folder |
|---|---|---|
| 1 | Sentiment analysis using traditional machine learning | [Lab 01 – Machine Learning](Lab_01-Machine_Learning/) |
| 2 | Using an LLM to develop an idea for an everyday student challenge | [Lab 02 – LLM Everyday Life](Lab_02-LLM_Everyday_Life/) |
| 3 | Building and training a small Transformer language model | [Lab 03 – Tiny Transformer](Lab_03-Tiny_Transformer/) |
| 4 | Fine-tuning an instruction model using LoRA | [Lab 04 – Fine-Tuning](Lab_04-Fine_Tune/) |
| 5 | Building a Retrieval-Augmented Generation pipeline | [Lab 05 – RAG Pipeline](Lab_05-RAG_Pipeline/) |
| 6 | Building a tool-using AI agent with memory, RAG and Google Calendar | [Lab 06 – AI Agents](Lab_06-AI_Agents/) |

The final reflection is available here: [Final Reflection](Final-Reflection.md).

## Overview of the practical work

- **Lab 1:** Cleaned and explored labelled review sentences, created Bag-of-Words and TF-IDF representations, trained Logistic Regression and Linear SVM classifiers, and compared their results.
- **Lab 2:** Developed **TillThen**, a student budgeting assistant concept focused on helping students understand how much they can safely spend each day. The folder includes a product concept, mock-up and clickable prototype.
- **Lab 3:** Implemented a small Transformer in PyTorch, trained it on a subset of TinyStories, evaluated its loss and perplexity, and generated sample stories.
- **Lab 4:** Fine-tuned `Qwen/Qwen2.5-0.5B-Instruct` with LoRA using a small question-and-answer dataset for a fictional computer shop called ByteBay Computers. The results also show the limitations of fine-tuning with a small dataset.
- **Lab 5:** Built a PDF question-answering application using local Ollama models, LangChain and ChromaDB. Extended the retrieval pipeline with BM25 keyword search, rank fusion and reranking, then compared four retrieval modes.
- **Lab 6:** Built an agent that can select and use tools, store information in SQLite memory, search the Lab 5 knowledge base and interact with Google Calendar with user approval.

## Main tools and technologies

Python, Pandas, NumPy, NLTK, scikit-learn, Matplotlib, PyTorch, Hugging Face Transformers, PEFT, TRL, Ollama (using `llama3.1:8b` for the Lab 6 agent), LangChain, ChromaDB, Streamlit, SQLite and the Google Calendar API.

The exact dependencies and setup instructions may differ between labs. Please refer to the README inside each lab folder before running its notebook or application.

## Running the practicals

These labs are separate practical exercises and do not share one common installation process. Open the relevant lab folder and follow its **How to run** instructions. Some practicals require local model downloads, a suitable Python environment, or Google Calendar API credentials.

## AI assistance and academic integrity

An AI assistant (Claude, by Anthropic) was used to help with parts of the code and product-development work, as described in the relevant lab documentation. I ran, tested and reviewed the practical work and recorded the results and limitations in the lab READMEs. The use of AI assistance is disclosed here so that the contribution is clear.

## Security note

Google Calendar OAuth files such as `credentials.json` and `token.json` contain sensitive information. They must remain private and must not be committed to the public repository. The Lab 6 documentation notes that these files are included in `.gitignore`. If credentials or tokens have ever been pushed to GitHub, removing the files from the latest commit is not enough: revoke or rotate the exposed credentials as well.

## Repository structure

```text
LLM-Practical-Portfolio/
├── Lab_01-Machine_Learning/
├── Lab_02-LLM_Everyday_Life/
├── Lab_03-Tiny_Transformer/
├── Lab_04-Fine_Tune/
├── Lab_05-RAG_Pipeline/
├── Lab_06-AI_Agents/
├── Final-Reflection.md
└── README.md
```

---
