"""
Retriever Module

Queries the ChromaDB vector store to retrieve the top-K most similar
document chunks for a given user query.

Input : User query string.
Output: List of dicts, each containing 'content', 'metadata', and 'score'.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

# Ensure project root is on sys.path for cross-package imports
_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import chromadb

from src.app.ingestion.embedder import get_embedding_model

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_COLLECTION_NAME = "executive_orders"
DEFAULT_TOP_K = 5


def retrieve(
    query: str,
    persist_dir: str | Path,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = DEFAULT_TOP_K,
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> List[Dict[str, Any]]:
    """
    Retrieve the top-K most similar chunks from ChromaDB for a given query.

    Parameters
    ----------
    query : str
        The user's question.
    persist_dir : str | Path
        Path to the ChromaDB persistence directory.
    collection_name : str
        Name of the ChromaDB collection to query.
    top_k : int
        Number of top results to return (default: 5).
    embedding_model_name : str
        HuggingFace model used for query embedding (must match ingestion model).

    Returns
    -------
    List[Dict[str, Any]]
        List of results, each with keys: 'content', 'metadata', 'score'.
        Sorted by relevance (highest similarity first).
    """
    if not query.strip():
        logger.warning("Empty query provided.")
        return []

    # Embed the query
    logger.info("Embedding query: '%s'", query[:100])
    model = get_embedding_model(embedding_model_name)
    query_embedding = model.embed_query(query)

    # Connect to ChromaDB
    persist_path = Path(persist_dir)
    if not persist_path.exists():
        logger.error("ChromaDB directory not found: %s. Run ingestion first.", persist_path)
        return []

    client = chromadb.PersistentClient(path=str(persist_path))
    collection = client.get_collection(name=collection_name)

    logger.info(
        "Querying collection '%s' (total docs: %d) for top %d results",
        collection_name,
        collection.count(),
        top_k,
    )

    # Query the vector store
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    # Parse results into a clean format
    retrieved = []
    for i in range(len(results["ids"][0])):
        retrieved.append({
            "content": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "score": 1 - results["distances"][0][i],  # ChromaDB cosine distance → similarity
        })

    logger.info(
        "Retrieved %d result(s). Top score: %.4f, Lowest score: %.4f",
        len(retrieved),
        retrieved[0]["score"] if retrieved else 0,
        retrieved[-1]["score"] if retrieved else 0,
    )

    return retrieved


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(PROJECT_ROOT))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    CHROMA_DIR = PROJECT_ROOT / "chroma_db"
    TEST_QUERY = "What is the executive order about mortgage credit?"

    logger.info("Running retriever test...")
    logger.info("Query: '%s'", TEST_QUERY)

    results = retrieve(query=TEST_QUERY, persist_dir=CHROMA_DIR)

    print(f"\n{'='*60}")
    print(f"  Retriever Test Results")
    print(f"{'='*60}")
    print(f"  Query   : {TEST_QUERY}")
    print(f"  Results : {len(results)}")

    for i, result in enumerate(results, start=1):
        source = Path(result["metadata"].get("source", "unknown")).name
        page = result["metadata"].get("page_number", "N/A")
        print(f"\n  --- Result {i} (score: {result['score']:.4f}) ---")
        print(f"  Source : {source} (page {page})")
        print(f"  Content: {result['content'][:200]}...")
    print(f"{'='*60}\n")
