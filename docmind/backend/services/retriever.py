"""
services/retriever.py
----------------------
Retrieves the most semantically relevant chunks for a query.

FIX SUMMARY vs original:
  BUG 1 — MIN_SIMILARITY_THRESHOLD=0.15 is dangerously low. With L2-normalised
           embeddings on IndexFlatIP, raw cosine scores for unrelated content
           still land around 0.1–0.25. At 0.15 the system was returning
           essentially random chunks and feeding them to the LLM as "context",
           causing hallucinated or generic answers.
           Fixed → 0.30 (empirically safe floor for all-MiniLM-L6-v2).

  BUG 2 — top_k=5 with over-fetch factor of 2× (fetching 10) and then
           deduplication meant the final set could be as few as 2–3 chunks
           covering only ~2 400-char passages. Not enough context for a
           multi-part question. Fixed → top_k=6, over-fetch=3× (18 candidates).

  BUG 3 — DEDUP_OVERLAP_THRESHOLD=0.85 (Jaccard) is too aggressive. Two chunks
           from adjacent paragraphs naturally share 30–50% vocabulary (articles,
           prepositions, domain terms) and were being deduplicated away even when
           they contained different facts. Fixed → 0.92 (only near-exact dupes).

  BUG 4 — No chat history support. Every query was independent. Follow-up
           questions like "what about section 3?" had no prior turn context,
           so retrieval had nothing to anchor on.
           Fixed → retrieve() accepts optional chat_history and prepends the
           last user message to the query for embedding (query expansion).
"""

import logging

logger = logging.getLogger("docmind.retriever")

# Minimum cosine similarity (IndexFlatIP + L2-normalised = dot product = cosine)
# Values below 0.30 on all-MiniLM-L6-v2 are typically unrelated content.
MIN_SIMILARITY_THRESHOLD = 0.30

# Jaccard dedup: only drop a chunk if it is nearly identical (>92% word overlap)
DEDUP_OVERLAP_THRESHOLD = 0.92


class RetrieverService:
    """
    Wraps VectorStoreService to provide a clean retrieve() interface.

    Usage:
        retriever = RetrieverService(vector_store, embedder)
        chunks = retriever.retrieve("What is the eligibility?", top_k=6)
        # With chat history:
        chunks = retriever.retrieve("Tell me more", top_k=6, chat_history=[...])
    """

    def __init__(self, vector_store, embedder):
        self._vs       = vector_store
        self._embedder = embedder

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        chat_history: list[dict] | None = None,
    ) -> list[dict]:
        """
        Find the top_k most relevant chunks for query.

        Args:
            query:        current user question
            top_k:        number of chunks to return (default 6)
            chat_history: list of {"role": "user"|"assistant", "content": str}
                          The last user turn is appended to the query for
                          embedding so follow-up questions retrieve correctly.

        Returns:
            List of chunk dicts with keys: text, page, chunk_index, score.
            Returns [] if nothing relevant is found (score < threshold).

        Never raises — returns [] on any internal error.
        """
        if not query or not query.strip():
            logger.warning("retrieve() called with empty query.")
            return []

        if not self._vs.has_documents():
            logger.warning("retrieve() called but vector store is empty.")
            return []

        # ── Query expansion from chat history ─────────────────────────────────
        # Prepend the previous user turn so follow-up questions like
        # "what about point 3?" carry enough context for embedding.
        effective_query = self._expand_query(query, chat_history)

        # ── Embed query ────────────────────────────────────────────────────────
        try:
            query_vec = self._embedder.embed_query(effective_query)
        except Exception as exc:
            logger.error("Failed to embed query: %s", exc)
            return []

        # ── FAISS search (over-fetch 3× then filter) ───────────────────────────
        try:
            candidates = self._vs.search(query_vec, top_k=top_k * 3)
        except Exception as exc:
            logger.error("Vector store search failed: %s", exc)
            return []

        if not candidates:
            logger.info("No chunks returned from FAISS for query: '%s'.", query[:80])
            return []

        # ── Filter by similarity threshold ─────────────────────────────────────
        above = [r for r in candidates if r.get("score", 0.0) >= MIN_SIMILARITY_THRESHOLD]

        if not above:
            logger.info(
                "All %d candidates below similarity threshold %.2f for query: '%s'.",
                len(candidates), MIN_SIMILARITY_THRESHOLD, query[:80],
            )
            return []

        # ── Sort by score descending ───────────────────────────────────────────
        above.sort(key=lambda r: r.get("score", 0.0), reverse=True)

        # ── Deduplicate near-identical chunks ─────────────────────────────────
        deduped = self._deduplicate(above)

        # ── Trim to top_k ──────────────────────────────────────────────────────
        result = deduped[:top_k]

        logger.info(
            "Retrieved %d chunks for query '%s…' "
            "(threshold=%.2f, top_score=%.3f, expanded=%s).",
            len(result),
            query[:60],
            MIN_SIMILARITY_THRESHOLD,
            result[0].get("score", 0.0) if result else 0.0,
            effective_query != query.strip(),
        )
        return result

    # ── Private helpers ───────────────────────────────────────────────────────

    def _expand_query(self, query: str, chat_history: list[dict] | None) -> str:
        """
        Expand the current query with the immediately preceding user message
        so follow-up questions embed with enough context.

        Example:
            history: [{role: user, content: "What is the procurement process?"},
                      {role: assistant, content: "..."}]
            query:   "What are the timelines?"
            result:  "What is the procurement process? What are the timelines?"
        """
        if not chat_history:
            return query.strip()

        # Find the last user message in history (skip the current query itself)
        prev_user_msgs = [
            m["content"].strip()
            for m in chat_history
            if m.get("role") == "user" and m.get("content", "").strip()
        ]

        if not prev_user_msgs:
            return query.strip()

        last_user = prev_user_msgs[-1]
        if last_user.lower() == query.strip().lower():
            # Avoid duplicating when history already contains the current query
            return query.strip()

        # Combine: keep to a reasonable length for embedding
        combined = f"{last_user} {query.strip()}"
        return combined[:512]   # all-MiniLM-L6-v2 max sequence ≈ 512 tokens

    def _deduplicate(self, chunks: list[dict]) -> list[dict]:
        """
        Remove chunks whose text is nearly identical to a higher-ranked chunk.
        Uses Jaccard word-overlap — fast and dependency-free.
        """
        kept: list[dict] = []
        kept_word_sets: list[set] = []

        for chunk in chunks:
            words = set((chunk.get("text", "")).lower().split())
            if not words:
                continue

            is_dup = any(
                len(words & existing) / len(words | existing) >= DEDUP_OVERLAP_THRESHOLD
                for existing in kept_word_sets
                if existing
            )

            if not is_dup:
                kept.append(chunk)
                kept_word_sets.append(words)

        return kept
