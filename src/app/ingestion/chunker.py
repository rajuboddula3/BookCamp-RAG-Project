"""
Document Chunker Module

Splits large Document objects into smaller chunks using LangChain's
RecursiveCharacterTextSplitter.

Input : List of LangChain Document objects (from loader.py).
Output: List of smaller LangChain Document objects with metadata preserved
        and enriched with chunk_index and chunk_size.
"""

import logging
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default chunking parameters
# ---------------------------------------------------------------------------
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


def chunk_documents(
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split documents into smaller chunks using recursive character splitting.

    Parameters
    ----------
    documents : List[Document]
        Source documents to split.
    chunk_size : int
        Maximum number of characters per chunk (default: 1000).
    chunk_overlap : int
        Number of overlapping characters between consecutive chunks (default: 200).

    Returns
    -------
    List[Document]
        Chunked documents with original metadata preserved plus chunk_index and chunk_size.
    """
    if not documents:
        logger.warning("No documents provided for chunking.")
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    logger.info(
        "Chunking %d document(s) with chunk_size=%d, chunk_overlap=%d",
        len(documents),
        chunk_size,
        chunk_overlap,
    )

    chunked_documents: List[Document] = []

    for doc in documents:
        chunks = text_splitter.split_text(doc.page_content)

        for chunk_index, chunk_text in enumerate(chunks):
            metadata = {
                **doc.metadata,
                "chunk_index": chunk_index,
                "chunk_size": len(chunk_text),
            }
            chunked_documents.append(
                Document(page_content=chunk_text, metadata=metadata)
            )

        logger.debug(
            "Document '%s' (page %s) → %d chunk(s)",
            doc.metadata.get("source", "unknown"),
            doc.metadata.get("page_number", "N/A"),
            len(chunks),
        )

    logger.info(
        "Chunking complete: %d document(s) → %d chunk(s)",
        len(documents),
        len(chunked_documents),
    )
    return chunked_documents


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(PROJECT_ROOT))

    from src.app.ingestion.loader import load_documents

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    DATA_DIR = PROJECT_ROOT / "Data"

    logger.info("Running chunker test...")

    # Step 1: Load documents
    docs = load_documents(DATA_DIR)
    logger.info("Loaded %d document(s) from loader", len(docs))

    # Step 2: Chunk documents
    chunks = chunk_documents(docs)

    print(f"\n{'='*60}")
    print(f"  Chunker Test Results")
    print(f"{'='*60}")
    print(f"  Input documents  : {len(docs)}")
    print(f"  Output chunks    : {len(chunks)}")

    if chunks:
        sizes = [c.metadata["chunk_size"] for c in chunks]
        print(f"  Avg chunk size   : {sum(sizes) // len(sizes)} chars")
        print(f"  Min chunk size   : {min(sizes)} chars")
        print(f"  Max chunk size   : {max(sizes)} chars")

        print(f"\n  Sample chunk (first 300 chars):")
        print(f"  Content : {chunks[0].page_content[:300]}...")
        print(f"  Metadata: {chunks[0].metadata}")
    print(f"{'='*60}\n")
