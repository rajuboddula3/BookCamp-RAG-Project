"""
Main Entry Point

Provides two modes:
  1. Ingestion mode  : python -m src.app.main --ingest
     Loads PDFs → chunks → embeds → stores in ChromaDB.

  2. Chat mode (default): python -m src.app.main
     Interactive Q&A loop over ingested executive orders.

Input : CLI flags + user queries (in chat mode).
Output: Ingestion logs or LLM-generated answers in the terminal.
"""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.config.config import settings

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    """Configure application-wide logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(PROJECT_ROOT / "app.log", mode="a"),
        ],
    )


# ---------------------------------------------------------------------------
# Ingestion Pipeline
# ---------------------------------------------------------------------------
def run_ingestion() -> None:
    """Execute the full ingestion pipeline: Load → Chunk → Embed → Store."""
    from src.app.ingestion.chunker import chunk_documents
    from src.app.ingestion.embedder import embed_documents
    from src.app.ingestion.loader import load_documents
    from src.app.ingestion.vector_store import store_embeddings

    logger.info("=" * 60)
    logger.info("  INGESTION PIPELINE STARTED")
    logger.info("=" * 60)

    # Step 1: Load
    logger.info("Step 1/4: Loading documents from '%s'", settings.DATA_DIR)
    documents = load_documents(settings.DATA_DIR)
    if not documents:
        logger.error("No documents loaded. Exiting ingestion.")
        return
    logger.info("Loaded %d document(s).", len(documents))

    # Step 2: Chunk
    logger.info("Step 2/4: Chunking documents (size=%d, overlap=%d)", settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
    chunks = chunk_documents(documents, chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)
    logger.info("Created %d chunk(s).", len(chunks))

    # Step 3: Embed
    logger.info("Step 3/4: Generating embeddings with '%s'", settings.EMBEDDING_MODEL)
    texts, embeddings, metadatas = embed_documents(chunks, model_name=settings.EMBEDDING_MODEL)
    logger.info("Generated %d embedding(s).", len(embeddings))

    # Step 4: Store
    logger.info("Step 4/4: Storing into ChromaDB at '%s' (batch_size=%d)", settings.CHROMA_PERSIST_DIR, settings.BATCH_SIZE)
    total = store_embeddings(
        texts=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        persist_dir=settings.CHROMA_PERSIST_DIR,
        collection_name=settings.COLLECTION_NAME,
        batch_size=settings.BATCH_SIZE,
    )

    logger.info("=" * 60)
    logger.info("  INGESTION COMPLETE — %d documents in collection", total)
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Chat Loop (Orchestration Pipeline)
# ---------------------------------------------------------------------------
def run_chat() -> None:
    """Run interactive Q&A chat loop over ingested executive orders."""
    from src.app.orchestration.augmentor import augment_prompt
    from src.app.orchestration.generator import generate
    from src.app.orchestration.retriever import retrieve

    # Verify ChromaDB exists
    if not settings.CHROMA_PERSIST_DIR.exists():
        logger.error(
            "ChromaDB not found at '%s'. Run ingestion first: python -m src.app.main --ingest",
            settings.CHROMA_PERSIST_DIR,
        )
        return

    print("\n" + "=" * 60)
    print("  Executive Orders RAG Chatbot")
    print("  Type your question and press Enter.")
    print("  Type 'exit' or 'quit' to stop.")
    print("=" * 60 + "\n")

    while True:
        try:
            query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        logger.info("User query: '%s'", query)

        # Step 1: Retrieve
        results = retrieve(
            query=query,
            persist_dir=settings.CHROMA_PERSIST_DIR,
            collection_name=settings.COLLECTION_NAME,
            top_k=settings.TOP_K,
            embedding_model_name=settings.EMBEDDING_MODEL,
        )

        if not results:
            print("\nAssistant: No relevant documents found for your query.\n")
            continue

        # Step 2: Augment
        messages = augment_prompt(query=query, retrieved_results=results)

        # Step 3: Generate
        answer = generate(messages)

        print(f"\nAssistant: {answer}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    """Parse CLI args and run the appropriate pipeline."""
    parser = argparse.ArgumentParser(
        description="Executive Orders RAG Chatbot",
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Run the ingestion pipeline (load, chunk, embed, store).",
    )
    args = parser.parse_args()

    setup_logging()

    if args.ingest:
        run_ingestion()
    else:
        run_chat()


if __name__ == "__main__":
    main()
