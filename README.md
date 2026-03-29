# Executive Orders RAG Chatbot

A production-grade Retrieval-Augmented Generation (RAG) chatbot that answers questions about U.S. government executive orders. Built with Python and LangChain, the application follows a two-pipeline architecture: **Ingestion** and **Orchestration**.

---

## Features

- Multi-format document loading (PDF, Word, CSV)
- Recursive text chunking with configurable size and overlap
- Local sentence-transformer embeddings (no external API needed)
- ChromaDB vector store with batch upserts and duplicate detection
- Top-K semantic retrieval with cosine similarity scoring
- Context-augmented prompt construction with source attribution
- Groq-powered LLM generation (Llama 3.3 70B)
- Interactive terminal chatbot with simple input loop
- Structured logging across all modules

---

## Architecture

### Pipeline 1 - Ingestion

```
Data/*.pdf
    |
    v
+----------+    +-----------+    +-----------+    +----------------+
|loader.py |---→|chunker.py |---→|embedder.py|---→|vector_store.py |
|(PyMuPDF) |    |(Recursive |    |(Sentence  |    |(ChromaDB +     |
|          |    | 1000/200) |    |Transformer|    | batch=100)     |
+----------+    +-----------+    +-----------+    +----------------+
```

### Pipeline 2 - Orchestration

```
User Question
    |
    v
+--------------+    +-------------+    +--------------+
|retriever.py  |---→|augmentor.py |---→|generator.py  |
|(ChromaDB     |    |(System      |    |(Groq LLM -   |
| top-K)       |    | prompt +    |    | Llama 3.3)   |
|              |    | context +   |    |              |
|              |    | query)      |    |              |
+--------------+    +-------------+    +--------------+
                                            |
                                            v
                                      Terminal Output
```

---

## Directory Structure

```
.
├── README.md
├── CLAUDE.md
├── .env                          # API keys (GROQ_API_KEY) - never commit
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
        ├── main.py               # CLI entrypoint - ingestion & chat loop
        ├── config/
        │   ├── __init__.py
        │   └── config.py         # Centralized configuration
        ├── ingestion/
        │   ├── __init__.py
        │   ├── loader.py         # Multi-format document loading (PDF, Word, CSV)
        │   ├── chunker.py        # Recursive text splitting (size=1000, overlap=200)
        │   ├── embedder.py       # Sentence-transformer embeddings (all-MiniLM-L6-v2)
        │   └── vector_store.py   # ChromaDB storage with batch upsert (batch_size=100)
        └── orchestration/
            ├── __init__.py
            ├── retriever.py      # Query vector DB, return top-K similar chunks
            ├── augmentor.py      # Build augmented prompt (system prompt + context + query)
            └── generator.py      # Send augmented prompt to Groq LLM, return answer
```

---

## Tech Stack

| Component         | Technology                                           |
|-------------------|------------------------------------------------------|
| Language          | Python 3.10+                                         |
| Framework         | LangChain                                            |
| PDF Loader        | PyMuPDF (`pymupdf`)                                  |
| Text Splitting    | LangChain `RecursiveCharacterTextSplitter`            |
| Embeddings        | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database   | ChromaDB (persistent, local)                         |
| LLM               | Groq API (`llama-3.3-70b-versatile`)                 |
| Config Management | `pydantic-settings` + `python-dotenv`                |
| Logging           | Python `logging` module (structured, per-module)     |

---

## Getting Started

### Prerequisites

- Python 3.10 or higher
- A [Groq API key](https://console.groq.com/keys)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd "Gen AI Bootcamp Project RAG"

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### Running the Application

```bash
# Step 1: Run the ingestion pipeline (loads PDFs into ChromaDB)
python -m src.app.main --ingest

# Step 2: Start the chatbot (interactive Q&A in terminal)
python -m src.app.main
```

### Running Individual Modules

Each module can be tested independently:

```bash
# From the project root
python -m src.app.ingestion.loader
python -m src.app.ingestion.chunker
python -m src.app.ingestion.embedder
python -m src.app.ingestion.vector_store
python -m src.app.orchestration.retriever
python -m src.app.orchestration.augmentor
python -m src.app.orchestration.generator
```

---

## Configuration

All settings are centralized in `src/app/config/config.py`:

| Parameter          | Default Value                              | Description                    |
|--------------------|--------------------------------------------|--------------------------------|
| `CHUNK_SIZE`       | 1000                                       | Max characters per chunk       |
| `CHUNK_OVERLAP`    | 200                                        | Overlap between chunks         |
| `BATCH_SIZE`       | 100                                        | Embeddings per ChromaDB batch  |
| `EMBEDDING_MODEL`  | `sentence-transformers/all-MiniLM-L6-v2`   | HuggingFace embedding model    |
| `LLM_MODEL`        | `llama-3.3-70b-versatile`                  | Groq LLM model                 |
| `LLM_TEMPERATURE`  | 0.1                                        | LLM sampling temperature       |
| `TOP_K`            | 5                                          | Number of retrieved chunks     |
| `DATA_DIR`         | `Data/`                                    | Source documents directory     |
| `CHROMA_PERSIST_DIR`| `chroma_db/`                              | ChromaDB persistence directory |

---

## Environment Variables

| Variable       | Required | Description          |
|----------------|----------|----------------------|
| `GROQ_API_KEY` | Yes      | API key for Groq LLM |

---

## Example Usage

```
============================================================
  Executive Orders RAG Chatbot
  Type your question and press Enter.
  Type 'exit' or 'quit' to stop.
============================================================

You: What is the executive order about mortgage credit?