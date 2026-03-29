"""
Centralized Configuration Module

All application settings are defined here. Secrets are loaded from a .env file,
and all paths are resolved relative to the project root.

Usage:
    from src.app.config.config import settings
"""

import logging
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# ---------------------------------------------------------------------------
# Project root (3 levels up from this file: config.py → config/ → app/ → src/ → root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load .env from project root
load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    # ---- Paths ----
    PROJECT_ROOT: Path = PROJECT_ROOT
    DATA_DIR: Path = PROJECT_ROOT / "Data"
    CHROMA_PERSIST_DIR: Path = PROJECT_ROOT / "chroma_db"

    # ---- Ingestion: Chunking ----
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    # ---- Ingestion: Embeddings ----
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ---- Ingestion: Vector Store ----
    COLLECTION_NAME: str = "executive_orders"
    BATCH_SIZE: int = 100

    # ---- Orchestration: Retrieval ----
    TOP_K: int = 5

    # ---- Orchestration: LLM (Groq) ----
    GROQ_API_KEY: str = ""
    LLM_MODEL: str = "llama-3.3-70b-versatile"
    LLM_TEMPERATURE: float = 0.1

    class Config:
        env_file = str(PROJECT_ROOT / ".env")
        env_file_encoding = "utf-8"
        extra = "ignore"


# Singleton instance
settings = Settings()
