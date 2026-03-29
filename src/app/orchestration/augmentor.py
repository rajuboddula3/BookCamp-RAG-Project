"""
Augmentor Module

Builds an augmented prompt by combining a system prompt, retrieved context
chunks, and the user's query into a structured format for the LLM.

Input : User query string + list of retrieved results (from retriever.py).
Output: List of message dicts (system + user) ready for the LLM.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are an expert assistant specializing in U.S. government executive orders. "
    "Answer the user's question based ONLY on the provided context. "
    "If the context does not contain enough information to answer the question, "
    "clearly state that the information is not available in the provided documents. "
    "Cite the source document and page number when possible."
)


def build_context(retrieved_results: List[Dict[str, Any]]) -> str:
    """
    Format retrieved chunks into a single context string.

    Parameters
    ----------
    retrieved_results : List[Dict[str, Any]]
        List of results from retriever.py, each with 'content', 'metadata', 'score'.

    Returns
    -------
    str
        Formatted context string with source attribution.
    """
    if not retrieved_results:
        return "No relevant context found."

    context_parts = []
    for i, result in enumerate(retrieved_results, start=1):
        source = Path(result["metadata"].get("source", "unknown")).name
        page = result["metadata"].get("page_number", "N/A")
        score = result.get("score", 0)

        context_parts.append(
            f"[Source {i}: {source}, Page {page}, Relevance: {score:.4f}]\n"
            f"{result['content']}"
        )

    return "\n\n---\n\n".join(context_parts)


def augment_prompt(
    query: str,
    retrieved_results: List[Dict[str, Any]],
    system_prompt: str = SYSTEM_PROMPT,
) -> List[Dict[str, str]]:
    """
    Build an augmented prompt combining system instructions, context, and query.

    Parameters
    ----------
    query : str
        The user's question.
    retrieved_results : List[Dict[str, Any]]
        Retrieved results from retriever.py.
    system_prompt : str
        System-level instructions for the LLM.

    Returns
    -------
    List[Dict[str, str]]
        List of message dicts with 'role' and 'content' keys,
        ready to be sent to the LLM.
    """
    context = build_context(retrieved_results)

    user_message = (
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        f"Please provide a detailed answer based on the context above."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    logger.info(
        "Augmented prompt built: %d context chunk(s), query length: %d chars",
        len(retrieved_results),
        len(query),
    )
    logger.debug("System prompt: %s", system_prompt[:100])
    logger.debug("User message length: %d chars", len(user_message))

    return messages


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.app.orchestration.retriever import retrieve

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    CHROMA_DIR = PROJECT_ROOT / "chroma_db"
    TEST_QUERY = "What is the executive order about mortgage credit?"

    logger.info("Running augmentor test...")

    # Step 1: Retrieve
    results = retrieve(query=TEST_QUERY, persist_dir=CHROMA_DIR)

    # Step 2: Augment
    messages = augment_prompt(query=TEST_QUERY, retrieved_results=results)

    print(f"\n{'='*60}")
    print(f"  Augmentor Test Results")
    print(f"{'='*60}")
    print(f"  Query            : {TEST_QUERY}")
    print(f"  Context chunks   : {len(results)}")
    print(f"  Messages created : {len(messages)}")
    print(f"\n  --- System Message ---")
    print(f"  {messages[0]['content'][:200]}")
    print(f"\n  --- User Message (first 500 chars) ---")
    print(f"  {messages[1]['content'][:500]}...")
    print(f"\n  Total prompt size: {sum(len(m['content']) for m in messages)} chars")
    print(f"{'='*60}\n")
