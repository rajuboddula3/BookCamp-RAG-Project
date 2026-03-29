"""
Document Embedder Module

Generates vector embeddings for chunked documents using a HuggingFace
sentence-transformer model running locally.

Input : List of chunked LangChain Document objects (from chunker.py).
Output: Tuple of (texts, embeddings, metadatas) ready for vector store ingestion.
"""

import logging
from typing import Dict, List, Tuple

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default embedding model
# ---------------------------------------------------------------------------
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> HuggingFaceEmbeddings:
    """
    Initialize and return a HuggingFace sentence-transformer embedding model.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier (default: all-MiniLM-L6-v2).

    Returns
    -------
    HuggingFaceEmbeddings
        LangChain-compatible embedding model instance.
    """
    logger.info("Loading embedding model: %s", model_name)
    model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    logger.info("Embedding model loaded successfully.")
    return model


def embed_documents(
    documents: List[Document],
    model_name: str = DEFAULT_MODEL_NAME,
) -> Tuple[List[str], List[List[float]], List[Dict]]:
    """
    Generate embeddings for a list of chunked documents.

    Parameters
    ----------
    documents : List[Document]
        Chunked documents to embed.
    model_name : str
        HuggingFace model identifier.

    Returns
    -------
    Tuple[List[str], List[List[float]], List[Dict]]
        - texts: list of document text strings
        - embeddings: list of embedding vectors
        - metadatas: list of metadata dicts
    """
    if not documents:
        logger.warning("No documents provided for embedding.")
        return [], [], []

    model = get_embedding_model(model_name)

    texts = [doc.page_content for doc in documents]
    metadatas = [doc.metadata for doc in documents]

    logger.info("Generating embeddings for %d chunk(s)...", len(texts))
    embeddings = model.embed_documents(texts)
    logger.info(
        "Embeddings generated: %d vectors of dimension %d",
        len(embeddings),
        len(embeddings[0]) if embeddings else 0,
    )

    return texts, embeddings, metadatas


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(PROJECT_ROOT))

    from src.app.ingestion.chunker import chunk_documents
    from src.app.ingestion.loader import load_documents

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    DATA_DIR = PROJECT_ROOT / "Data"

    logger.info("Running embedder test...")

    # Step 1: Load documents
    docs = load_documents(DATA_DIR)

    # Step 2: Chunk documents
    chunks = chunk_documents(docs)

    # Step 3: Embed chunks
    texts, embeddings, metadatas = embed_documents(chunks)

    print(f"\n{'='*60}")
    print(f"  Embedder Test Results")
    print(f"{'='*60}")
    print(f"  Input chunks       : {len(chunks)}")
    print(f"  Embeddings created : {len(embeddings)}")
    if embeddings:
        print(f"  Embedding dimension: {len(embeddings[0])}")
        print(f"\n  Sample embedding (first 5 values):")
        print(f"  {embeddings[0][:5]}")
        print(f"  Source: {metadatas[0].get('source', 'N/A')}")
    print(f"{'='*60}\n")
