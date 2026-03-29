"""
Vector Store Module

Stores document embeddings into a persistent ChromaDB collection using
batch upserts. Uses content-based hashing for document IDs so that
re-ingestion skips already-stored chunks.

Input : Tuple of (texts, embeddings, metadatas) from embedder.py.
Output: Persisted ChromaDB collection on disk.
"""

import hashlib
import logging
from pathlib import Path
from typing import Dict, List

import chromadb

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_COLLECTION_NAME = "executive_orders"
DEFAULT_BATCH_SIZE = 100


def _generate_doc_id(text: str) -> str:
    """Generate a deterministic ID from document content using SHA-256 hash."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_chroma_client(persist_dir: str | Path) -> chromadb.PersistentClient:
    """
    Initialize and return a persistent ChromaDB client.

    Parameters
    ----------
    persist_dir : str | Path
        Directory where ChromaDB persists its data.

    Returns
    -------
    chromadb.PersistentClient
    """
    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)
    logger.info("Initializing ChromaDB client at: %s", persist_path)
    return chromadb.PersistentClient(path=str(persist_path))


def get_or_create_collection(
    client: chromadb.PersistentClient,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> chromadb.Collection:
    """
    Get or create a ChromaDB collection.

    Parameters
    ----------
    client : chromadb.PersistentClient
        ChromaDB client instance.
    collection_name : str
        Name of the collection.

    Returns
    -------
    chromadb.Collection
    """
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    logger.info(
        "Collection '%s' ready (existing documents: %d)",
        collection_name,
        collection.count(),
    )
    return collection


def store_embeddings(
    texts: List[str],
    embeddings: List[List[float]],
    metadatas: List[Dict],
    persist_dir: str | Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """
    Store embeddings into ChromaDB in batches.

    Parameters
    ----------
    texts : List[str]
        Document text strings.
    embeddings : List[List[float]]
        Corresponding embedding vectors.
    metadatas : List[Dict]
        Corresponding metadata dicts.
    persist_dir : str | Path
        ChromaDB persistence directory.
    collection_name : str
        Name of the ChromaDB collection.
    batch_size : int
        Number of documents per upsert batch (default: 100).

    Returns
    -------
    int
        Total number of documents in the collection after ingestion.
    """
    if not texts:
        logger.warning("No data provided for storage.")
        return 0

    client = get_chroma_client(persist_dir)
    collection = get_or_create_collection(client, collection_name)

    # Generate deterministic IDs based on content
    doc_ids = [_generate_doc_id(text) for text in texts]

    # Filter out already-ingested documents
    existing_ids = set(collection.get(ids=doc_ids, include=[])["ids"])
    new_indices = [i for i, doc_id in enumerate(doc_ids) if doc_id not in existing_ids]

    if not new_indices:
        logger.info("All %d document(s) already exist in the collection. Skipping.", len(texts))
        return collection.count()

    new_ids = [doc_ids[i] for i in new_indices]
    new_texts = [texts[i] for i in new_indices]
    new_embeddings = [embeddings[i] for i in new_indices]
    new_metadatas = [metadatas[i] for i in new_indices]

    logger.info(
        "Inserting %d new document(s) (%d already exist). Batch size: %d",
        len(new_ids),
        len(texts) - len(new_ids),
        batch_size,
    )

    # Batch upsert
    total_batches = (len(new_ids) + batch_size - 1) // batch_size
    for batch_num in range(total_batches):
        start = batch_num * batch_size
        end = min(start + batch_size, len(new_ids))

        collection.upsert(
            ids=new_ids[start:end],
            documents=new_texts[start:end],
            embeddings=new_embeddings[start:end],
            metadatas=new_metadatas[start:end],
        )

        logger.info(
            "Batch %d/%d: upserted %d document(s)",
            batch_num + 1,
            total_batches,
            end - start,
        )

    total_count = collection.count()
    logger.info("Storage complete. Total documents in collection: %d", total_count)
    return total_count


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(PROJECT_ROOT))

    from src.app.ingestion.chunker import chunk_documents
    from src.app.ingestion.embedder import embed_documents
    from src.app.ingestion.loader import load_documents

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    DATA_DIR = PROJECT_ROOT / "Data"
    CHROMA_DIR = PROJECT_ROOT / "chroma_db"

    logger.info("Running vector store test...")

    # Step 1: Load → Chunk → Embed
    docs = load_documents(DATA_DIR)
    chunks = chunk_documents(docs)
    texts, embeddings, metadatas = embed_documents(chunks)

    # Step 2: Store into ChromaDB
    total = store_embeddings(texts, embeddings, metadatas, persist_dir=CHROMA_DIR)

    print(f"\n{'='*60}")
    print(f"  Vector Store Test Results")
    print(f"{'='*60}")
    print(f"  Chunks embedded    : {len(texts)}")
    print(f"  Total in collection: {total}")
    print(f"  ChromaDB path      : {CHROMA_DIR}")

    # Step 3: Verify re-ingestion skips duplicates
    logger.info("Testing re-ingestion (should skip all)...")
    total_again = store_embeddings(texts, embeddings, metadatas, persist_dir=CHROMA_DIR)
    print(f"\n  Re-ingestion test  : {'PASSED (skipped duplicates)' if total == total_again else 'FAILED'}")
    print(f"{'='*60}\n")
