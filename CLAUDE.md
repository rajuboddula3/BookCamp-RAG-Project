# Executive Orders RAG Chatbot

## Project Overview

A production-grade Retrieval-Augmented Generation (RAG) chatbot that answers questions about government executive orders. Built with Python and LangChain, the application follows a two-pipeline architecture: **Ingestion** and **Orchestration (Retrieval + Generation)**.

---

## Directory Structure

```
.
├── CLAUDE.md
├── .env                          # API keys (GROQ_API_KEY, HF_API_KEY) - never commit
├── .env.example                  # Template for required environment variables
├── .gitignore
├── requirements.txt
├── Data/                         # Source PDFs (executive orders)
│   ├── 2026-05384.pdf
│   ├── 2026-05388.pdf
│   ├── 2026-05497.pdf
│   ├── 2026-05867.pdf
│   └── 2026-06075.pdf
├── chroma_db/                    # Persisted ChromaDB vector store (gitignored)
└── src/
    └── app/
        ├── __init__.py
        ├── main.py               # CLI entrypoint - runs the chatbot loop
        ├── config/
        │   ├── __init__.py
        │   └── config.py         # Centralized configuration (paths, model names, chunk sizes, etc.)
        ├── ingestion/
        │   ├── __init__.py
        │   ├── loader.py         # PDF loading using PyMuPDF (fitz)
        │   ├── chunker.py        # Recursive text splitting (size=1000, overlap=200)
        │   ├── embedder.py       # Sentence-transformer embeddings via HuggingFace
        │   └── vector_store.py   # ChromaDB storage with batch upsert (batch_size=100)
        └── orchestration/
            ├── __init__.py
            ├── retriever.py      # Query the vector DB, return top-K similar chunks
            ├── augmentor.py      # Build augmented prompt (system prompt + context + query)
            └── generator.py      # Send augmented prompt to Groq LLM, return answer
```

---

## Architecture

### Pipeline 1 — Ingestion

```
Data/*.pdf
    │
    ▼
┌──────────┐    ┌───────────┐    ┌───────────┐    ┌──────────────┐
│ loader.py│───▶│chunker.py │───▶│embedder.py│───▶│vector_store.py│
│ (PyMuPDF)│    │(Recursive │    │(Sentence  │    │(ChromaDB +   │
│          │    │ 1000/200) │    │Transformer│    │ batch=100)   │
└──────────┘    └───────────┘    └───────────┘    └──────────────┘
```

### Pipeline 2 — Orchestration (Retrieval + Generation)

```
User Question
    │
    ▼
┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│ retriever.py │───▶│ augmentor.py│───▶│ generator.py │
│ (ChromaDB    │    │ (System     │    │ (Groq LLM - │
│  top-K)      │    │  prompt +   │    │  Llama model)│
│              │    │  context +  │    │              │
│              │    │  query)     │    │              │
└──────────────┘    └─────────────┘    └──────────────┘
                                            │
                                            ▼
                                      Terminal Output
```

---

## Tech Stack

| Component         | Technology                                          |
|-------------------|-----------------------------------------------------|
| Language          | Python 3.10+                                        |
| Framework         | LangChain                                           |
| PDF Loader        | PyMuPDF (`pymupdf`)                                 |
| Text Splitting    | LangChain `RecursiveCharacterTextSplitter`           |
| Embeddings        | HuggingFace `sentence-transformers/all-MiniLM-L6-v2`|
| Vector Database   | ChromaDB (persistent, local)                        |
| LLM               | Groq API (`llama-3.3-70b-versatile`)                |
| Config Management | `python-dotenv` for secrets, `config.py` for params |
| Logging           | Python `logging` module (structured, per-module)    |

---

## Key Configuration (src/app/config/config.py)

| Parameter              | Value                                      |
|------------------------|--------------------------------------------|
| `CHUNK_SIZE`           | 1000                                       |
| `CHUNK_OVERLAP`        | 200                                        |
| `BATCH_SIZE`           | 100                                        |
| `EMBEDDING_MODEL`      | `sentence-transformers/all-MiniLM-L6-v2`   |
| `LLM_MODEL`            | `llama-3.3-70b-versatile`                  |
| `TOP_K`                | 5                                          |
| `DATA_DIR`             | `Data/`                                    |
| `CHROMA_PERSIST_DIR`   | `chroma_db/`                               |

---

## Environment Variables (.env)

```
GROQ_API_KEY=your_groq_api_key_here
```

---

## Logging Strategy

- Each module initializes its own logger via `logging.getLogger(__name__)`.
- Log levels: `INFO` for pipeline progress, `DEBUG` for detailed processing, `ERROR` for failures.
- Format: `%(asctime)s - %(name)s - %(levelname)s - %(message)s`
- Configured once in `main.py` and propagated through the module hierarchy.

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up environment variables
cp .env.example .env
# Edit .env and add your GROQ_API_KEY

# 3. Run the ingestion pipeline (loads PDFs into ChromaDB)
python -m src.app.main --ingest

# 4. Run the chatbot (interactive Q&A in terminal)
python -m src.app.main
```

---

## Development Guidelines

- All file paths are resolved relative to the project root using `pathlib.Path`.
- No hardcoded secrets — all API keys live in `.env`.
- Each module is self-contained with a single responsibility.
- Functions include docstrings and type hints for production readability.
- Errors are caught and logged, not silently swallowed.
