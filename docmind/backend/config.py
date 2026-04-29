"""
utils/config.py
----------------
Centralised configuration using pydantic-settings.
Reads from environment variables and .env file automatically.
"""

import os
from functools import lru_cache
from typing import Optional

# Load .env file before importing settings (if python-dotenv is installed)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv is optional; env vars can be set directly


class Settings:
    """Application settings — read once and cached."""

    # Server
    host: str      = os.getenv("HOST", "0.0.0.0")
    port: int      = int(os.getenv("PORT", "8000"))

    # OpenAI
    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
    openai_model: str             = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Embedding
    hf_model: str = os.getenv("HF_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # Local LLM fallback
    hf_llm_model: str = os.getenv("HF_LLM_MODEL", "google/flan-t5-base")

    # Chunking
    chunk_size: int    = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))

    # Retrieval
    top_k: int = int(os.getenv("TOP_K", "5"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
