"""
Generator Module

Sends the augmented prompt to the Groq LLM and returns the generated response.

Input : List of message dicts (from augmentor.py) with 'role' and 'content' keys.
Output: LLM response string.
"""

import logging
import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from langchain_groq import ChatGroq

from src.app.config.config import settings

logger = logging.getLogger(__name__)


def get_llm(
    model_name: str | None = None,
    temperature: float | None = None,
) -> ChatGroq:
    """
    Initialize and return a Groq LLM instance.

    Parameters
    ----------
    model_name : str | None
        Groq model identifier. Falls back to settings.LLM_MODEL.
    temperature : float | None
        Sampling temperature. Falls back to settings.LLM_TEMPERATURE.

    Returns
    -------
    ChatGroq
        LangChain-compatible Groq chat model.
    """
    model_name = model_name or settings.LLM_MODEL
    temperature = temperature if temperature is not None else settings.LLM_TEMPERATURE

    logger.info("Initializing Groq LLM: model=%s, temperature=%s", model_name, temperature)
    llm = ChatGroq(
        model=model_name,
        temperature=temperature,
        api_key=settings.GROQ_API_KEY,
    )
    return llm


def generate(messages: list[dict[str, str]], model_name: str | None = None) -> str:
    """
    Send augmented prompt to the Groq LLM and return the response.

    Parameters
    ----------
    messages : list[dict[str, str]]
        List of message dicts with 'role' and 'content' keys.
    model_name : str | None
        Optional model override.

    Returns
    -------
    str
        The LLM's generated response text.
    """
    if not messages:
        logger.warning("No messages provided to generator.")
        return ""

    llm = get_llm(model_name=model_name)

    logger.info("Sending prompt to Groq LLM (%d messages)...", len(messages))

    # Convert dicts to LangChain message format
    from langchain_core.messages import HumanMessage, SystemMessage

    lc_messages = []
    for msg in messages:
        if msg["role"] == "system":
            lc_messages.append(SystemMessage(content=msg["content"]))
        else:
            lc_messages.append(HumanMessage(content=msg["content"]))

    response = llm.invoke(lc_messages)
    answer = response.content

    logger.info("Response received: %d chars", len(answer))
    return answer


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from src.app.orchestration.augmentor import augment_prompt
    from src.app.orchestration.retriever import retrieve

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    CHROMA_DIR = Path(_PROJECT_ROOT) / "chroma_db"
    TEST_QUERY = "What is the executive order about mortgage credit?"

    logger.info("Running generator test...")
    logger.info("Query: '%s'", TEST_QUERY)

    # Step 1: Retrieve
    results = retrieve(query=TEST_QUERY, persist_dir=CHROMA_DIR)

    # Step 2: Augment
    messages = augment_prompt(query=TEST_QUERY, retrieved_results=results)

    # Step 3: Generate
    answer = generate(messages)

    print(f"\n{'='*60}")
    print(f"  Generator Test Results")
    print(f"{'='*60}")
    print(f"  Query : {TEST_QUERY}")
    print(f"\n  Answer:")
    print(f"  {answer}")
    print(f"{'='*60}\n")
