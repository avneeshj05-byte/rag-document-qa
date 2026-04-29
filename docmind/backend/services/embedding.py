"""
services/embedding.py
----------------------
Converts text into dense vector embeddings.

Primary:  HuggingFace sentence-transformers (all-MiniLM-L6-v2 by default)
Fallback: OpenAI text-embedding-ada-002  (if OPENAI_API_KEY env var is set)

Thread-safe: the HuggingFace model is loaded once and cached as a class-level
singleton to avoid reloading on every request.
"""

import logging
import os
import threading
from typing import Optional

import numpy as np

logger = logging.getLogger("docmind.embedding")

# Default HuggingFace model — fast, CPU-friendly, 384-dimensional embeddings
DEFAULT_HF_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingService:
    """
    Provides:
        embed_chunks(chunks)  → list[np.ndarray]
        embed_query(text)     → np.ndarray
    """

    # Class-level cache so the model is loaded only once per process
    _hf_model    = None
    _hf_lock     = threading.Lock()
    _model_name  = None

    def __init__(self, model_name: Optional[str] = None):
        self._model_name_cfg = model_name or os.getenv("HF_MODEL", DEFAULT_HF_MODEL)

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def embed_chunks(self, chunks: list[dict]) -> list[np.ndarray]:
        """
        Embed a list of chunk dicts.

        Args:
            chunks: [{"text": str, ...}, ...]

        Returns:
            List of numpy arrays, one per chunk.

        Raises:
            ValueError: if chunks is empty or texts are all blank.
            RuntimeError: if no embedding backend is available.
        """
        if not chunks:
            raise ValueError("embed_chunks received an empty chunk list.")

        texts = [c.get("text", "") for c in chunks]
        texts = [t for t in texts if t and t.strip()]

        if not texts:
            raise ValueError("All chunks have empty text — nothing to embed.")

        return self._embed_texts(texts)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string.

        Returns:
            A 1-D numpy array.

        Raises:
            ValueError: if query is blank.
        """
        if not query or not query.strip():
            raise ValueError("Query text is empty.")

        vectors = self._embed_texts([query.strip()])
        return vectors[0]

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        """Route to the best available backend."""
        # Try HuggingFace sentence-transformers first
        try:
            return self._embed_hf(texts)
        except ImportError:
            logger.warning("sentence-transformers not installed — falling back to OpenAI.")
        except Exception as exc:
            logger.warning("HuggingFace embedding failed: %s — falling back to OpenAI.", exc)

        # Fallback: OpenAI
        try:
            return self._embed_openai(texts)
        except ImportError:
            raise RuntimeError(
                "No embedding backend available. "
                "Install sentence-transformers: `pip install sentence-transformers`"
            )
        except Exception as exc:
            raise RuntimeError(f"OpenAI embedding also failed: {exc}") from exc

    def _embed_hf(self, texts: list[str]) -> list[np.ndarray]:
        """Embed via HuggingFace sentence-transformers (cached singleton)."""
        from sentence_transformers import SentenceTransformer

        model = self._get_hf_model()
        # encode() returns a 2-D numpy array: (n_texts, embedding_dim)
        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,   # L2-normalise → cosine ≡ dot product
        )

        if embeddings is None or len(embeddings) == 0:
            raise RuntimeError("HuggingFace model returned empty embeddings.")

        return [embeddings[i] for i in range(len(embeddings))]

    def _embed_openai(self, texts: list[str]) -> list[np.ndarray]:
        """Embed via OpenAI API (requires OPENAI_API_KEY env var)."""
        import openai

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

        client = openai.OpenAI(api_key=api_key)
        response = client.embeddings.create(
            model="text-embedding-ada-002",
            input=texts,
        )

        vectors = []
        for item in response.data:
            vec = np.array(item.embedding, dtype=np.float32)
            # L2-normalise for consistency with HuggingFace output
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors.append(vec)

        return vectors

    def _get_hf_model(self):
        """
        Load (or return cached) HuggingFace SentenceTransformer model.
        Thread-safe: only one thread loads the model; others wait.
        """
        if (
            EmbeddingService._hf_model is not None
            and EmbeddingService._model_name == self._model_name_cfg
        ):
            return EmbeddingService._hf_model

        with EmbeddingService._hf_lock:
            # Double-check after acquiring lock
            if (
                EmbeddingService._hf_model is not None
                and EmbeddingService._model_name == self._model_name_cfg
            ):
                return EmbeddingService._hf_model

            logger.info("Loading HuggingFace model: %s …", self._model_name_cfg)
            from sentence_transformers import SentenceTransformer

            EmbeddingService._hf_model   = SentenceTransformer(self._model_name_cfg)
            EmbeddingService._model_name = self._model_name_cfg
            logger.info("Model loaded successfully.")

        return EmbeddingService._hf_model
