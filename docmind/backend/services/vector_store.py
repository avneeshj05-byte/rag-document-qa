"""
services/vector_store.py
-------------------------
Wraps a FAISS flat-IP index as the vector database.

Responsibilities:
  • add_chunks(chunks, embedder)  — embed + store new chunks
  • search(query_vector, top_k)   — return top-k similar chunks with scores
  • has_documents()               — guard: True if index is non-empty
  • chunk_count()                 — total chunks indexed
  • reset()                       — clear everything

Thread safety: a threading.Lock guards all mutations.

Why Flat-IP?
  HuggingFace embeddings are L2-normalised (||v|| = 1), so inner product ≡
  cosine similarity. We use IndexFlatIP for exact (brute-force) search —
  no approximation errors, suitable for most document sizes (< 1 M chunks).
  For very large corpora swap to IndexIVFFlat.
"""

import logging
import threading
from typing import Optional

import numpy as np

logger = logging.getLogger("docmind.vector_store")


class VectorStoreService:
    """
    In-memory FAISS index with a parallel metadata store.
    The metadata store maps vector index positions → chunk dicts.
    """

    def __init__(self):
        self._lock      = threading.Lock()
        self._index     = None          # faiss.IndexFlatIP — built on first add
        self._metadata: list[dict] = [] # parallel list to FAISS positions
        self._dim: Optional[int]   = None

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: list[dict], embedder) -> None:
        """
        Embed all chunks and add them to the FAISS index.

        Args:
            chunks:  list of {"text": str, "page": int, "chunk_index": int}
            embedder: EmbeddingService instance

        Raises:
            ValueError:  chunks is empty
            RuntimeError: FAISS add failed
        """
        if not chunks:
            raise ValueError("add_chunks: received empty chunk list.")

        # Embed
        vectors: list[np.ndarray] = embedder.embed_chunks(chunks)

        if not vectors or len(vectors) != len(chunks):
            raise RuntimeError(
                f"Embedding returned {len(vectors)} vectors for {len(chunks)} chunks."
            )

        dim = vectors[0].shape[0]
        matrix = np.stack(vectors).astype(np.float32)   # (N, dim)

        with self._lock:
            self._ensure_index(dim)
            self._index.add(matrix)                      # type: ignore[union-attr]
            self._metadata.extend(chunks)

        logger.info(
            "Added %d chunks to FAISS index. Total: %d.", len(chunks), len(self._metadata)
        )

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[dict]:
        """
        Find the top_k most similar chunks to the query vector.

        Returns:
            List of chunk dicts with an extra "score" key (0.0 – 1.0).
            May return fewer than top_k if the index is small.
            Returns [] if the index is empty.
        """
        with self._lock:
            if self._index is None or self._index.ntotal == 0:
                logger.warning("search() called on empty FAISS index.")
                return []

            # Clamp top_k to available documents
            k = min(top_k, self._index.ntotal)

            query_matrix = query_vector.reshape(1, -1).astype(np.float32)

            try:
                # D: (1, k) distances  |  I: (1, k) indices
                distances, indices = self._index.search(query_matrix, k)
            except Exception as exc:
                logger.error("FAISS search error: %s", exc)
                return []

            distances = distances[0]   # flatten
            indices   = indices[0]

        results: list[dict] = []
        for dist, idx in zip(distances, indices):
            if idx < 0 or idx >= len(self._metadata):
                # FAISS returns -1 for padding when fewer than k results exist
                continue
            chunk = dict(self._metadata[idx])     # copy to avoid mutation
            # Cosine similarity is already in [-1, 1] — clip to [0, 1]
            chunk["score"] = float(np.clip(dist, 0.0, 1.0))
            results.append(chunk)

        return results

    def has_documents(self) -> bool:
        """True if at least one chunk has been indexed."""
        with self._lock:
            return self._index is not None and self._index.ntotal > 0

    def chunk_count(self) -> int:
        """Number of chunks currently in the index."""
        with self._lock:
            return self._index.ntotal if self._index else 0

    def reset(self) -> None:
        """Wipe the entire index."""
        with self._lock:
            self._index    = None
            self._metadata = []
            self._dim      = None
        logger.info("FAISS index reset.")

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _ensure_index(self, dim: int) -> None:
        """
        Create or validate the FAISS index.
        Must be called while holding self._lock.
        """
        try:
            import faiss
        except ImportError:
            raise RuntimeError(
                "FAISS is not installed. Run: pip install faiss-cpu"
            )

        if self._index is None:
            self._dim   = dim
            self._index = faiss.IndexFlatIP(dim)
            logger.info("FAISS IndexFlatIP created with dim=%d.", dim)
        elif dim != self._dim:
            raise RuntimeError(
                f"Dimension mismatch: index was built with dim={self._dim}, "
                f"but new embeddings have dim={dim}. "
                "Reset the index before adding documents from a different model."
            )
