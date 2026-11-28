# 📚 Advanced RAG Document Assistant

Ask questions about your PDF, DOCX and TXT documents and get answers with source citations. Built with LangChain, Google Gemini, FAISS and Streamlit.

![App screenshot](docs/screenshot.png)

## Features

- **Multi-query retrieval:** the LLM rewrites each question in several ways
- **Hybrid search:** FAISS semantic search and BM25 keyword search, merged with Reciprocal Rank Fusion
- **Parent-child chunking:** searches small chunks and answers from larger ones
- **Cross-encoder reranking:** reorders results by relevance, with a keyword-based fallback
- **Context refinement:** filters weak results and limits context size
- **Conversation memory:** handles follow-up questions
- **Retrieval details view:** shows what happens at each step

## How it works

```
Question
  -> Query variants
  -> Hybrid retrieval (FAISS + BM25)
  -> Parent chunk recovery
  -> Reranking
  -> Context refinement
  -> Gemini answer with sources
```

## Tech stack

Python, LangChain, Google Gemini, FAISS, BM25, Sentence-Transformers, Streamlit, Pytest

## Setup

**Requirements:** Python 3.10 or newer and a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

### 1. Clone the repository

```bash
git clone https://github.com/Atanu2004-dev/first-RAG-project.git
cd first-RAG-project
```

### 2. Create a virtual environment

```bash
python -m venv env

# Windows
env\Scripts\activate

# macOS / Linux
source env/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your settings

Copy `.env.example` to `.env` and fill in the values:

```
GEMINI_API_KEY=your-api-key
GEMINI_CHAT_MODEL=your-gemini-chat-model
GEMINI_EMBEDDING_MODEL=your-gemini-embedding-model
VECTOR_DB=faiss
```

Available model names are listed in the [Gemini API docs](https://ai.google.dev/gemini-api/docs/models).

### 5. Create sample documents and build the index

```bash
python scripts/generate_sample_documents.py
python scripts/build_index.py
```

This creates sample documents about a fictional company, TechNova. To use your own files, place them in `data/document/`.

### 6. Run the app

```bash
streamlit run app.py
```

## Usage

1. Build the vector database from the sidebar, if you have not already.
2. Ask a question, for example:
   - "How many days of annual leave do employees get?"
   - "What is the password policy?"
   - "How much does the Growth plan cost?"
3. Turn on **Show Retrieval Details** to see the retrieved and reranked chunks.

To add files, upload them, click **Save uploaded files**, then **Update Vector DB**. After editing an existing file, use **Build Vector DB** to rebuild.

## Run tests

```bash
python -m pytest
```

## Project structure

```
├── app.py              # Streamlit interface
├── config.py           # Settings
├── llm_client.py       # Gemini chat and embedding models
├── scripts/            # Sample data and index building
├── src/
│   ├── ingestion.py    # Load and clean documents
│   ├── chunking.py     # Parent-child chunking
│   ├── indexing.py     # Vector store and document store
│   ├── retrieval.py    # Multi-query and hybrid retrieval
│   ├── reranking.py    # Reranking
│   ├── refinement.py   # Context filtering and formatting
│   ├── memory.py       # Chat history
│   └── rag_pipeline.py # Full pipeline
└── tests/              # Tests
```

## Author

[Atanu2004-dev](https://github.com/Atanu2004-dev)


## Evaluation

Retrieval was tested on 25 questions over the sample documents (10 parent chunks).

| Method | Hit Rate@1 | Hit Rate@4 | MRR@4 | Avg time (s) |
|---|---|---|---|---|
| Vector only | 88.0% | 100.0% | 0.940 | 0.99 |
| Hybrid (vector + BM25) | 84.0% | 100.0% | 0.920 | 0.65 |
| Full pipeline | 88.0% | 96.0% | 0.920 | 10.99 |

On this small test set, the full pipeline did not improve on vector search and was much slower. A larger and harder test set is needed to compare the methods properly.

Run it with `python scripts/evaluate.py`.