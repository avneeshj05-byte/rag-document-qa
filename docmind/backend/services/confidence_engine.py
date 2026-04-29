"""
services/confidence_engine.py
-------------------------------
Assigns a confidence label and numeric score to a generated answer.

Scoring factors (all weighted, all in [0, 1]):
  1. avg_similarity  — average cosine similarity of retrieved chunks to query
  2. chunk_support   — how many chunks support the answer (more = higher)
  3. answer_coverage — how much of the answer text comes from chunk vocabulary
  4. top_score_bonus — extra weight if the best chunk is very high confidence

Final score → label:
  [0.00 – 0.40)  → Low
  [0.40 – 0.70)  → Medium
  [0.70 – 1.00]  → High
"""

import logging
import re
from typing import Tuple

logger = logging.getLogger("docmind.confidence_engine")

# ── Thresholds ────────────────────────────────────────────────────────────────
LOW_UPPER    = 0.40
MEDIUM_UPPER = 0.70

# ── Weights (must sum to 1.0) ─────────────────────────────────────────────────
W_AVG_SIM      = 0.45
W_CHUNK_SUPPORT = 0.25
W_COVERAGE      = 0.20
W_TOP_BONUS     = 0.10

assert abs(W_AVG_SIM + W_CHUNK_SUPPORT + W_COVERAGE + W_TOP_BONUS - 1.0) < 1e-6


class ConfidenceEngine:
    """
    Usage:
        label, score = ConfidenceEngine().score(retrieved_chunks, answer)
        # label: "Low" | "Medium" | "High"
        # score: float in [0, 1]
    """

    def score(
        self,
        retrieved_chunks: list[dict],
        answer: str,
    ) -> Tuple[str, float]:
        """
        Compute confidence for a generated answer given the retrieved chunks.

        Returns:
            (label, score) where label ∈ {"Low", "Medium", "High"}
                           and score ∈ [0.0, 1.0].

        Never raises — returns ("Low", 0.0) on any internal error.
        """
        try:
            return self._compute(retrieved_chunks, answer)
        except Exception as exc:
            logger.error("Confidence scoring error: %s", exc)
            return ("Low", 0.0)

    # ──────────────────────────────────────────────────────────────────────────
    # Private
    # ──────────────────────────────────────────────────────────────────────────

    def _compute(self, chunks: list[dict], answer: str) -> Tuple[str, float]:
        if not chunks:
            return ("Low", 0.0)

        if not answer or not answer.strip():
            return ("Low", 0.0)

        scores = [float(c.get("score", 0.0)) for c in chunks]
        scores = [max(0.0, min(1.0, s)) for s in scores]   # clamp

        # ── Factor 1: average similarity ──────────────────────────────────────
        avg_sim = sum(scores) / len(scores) if scores else 0.0

        # ── Factor 2: chunk support ───────────────────────────────────────────
        # normalise: 1 chunk = 0.2, 3+ chunks = 0.6+, 5 chunks = 1.0
        chunk_support = min(1.0, len(chunks) / 5.0)

        # ── Factor 3: answer–context vocabulary coverage ──────────────────────
        coverage = self._vocabulary_coverage(chunks, answer)

        # ── Factor 4: top-chunk bonus ─────────────────────────────────────────
        top_score = max(scores) if scores else 0.0
        top_bonus = top_score  # already in [0, 1]

        # ── Weighted sum ──────────────────────────────────────────────────────
        final_score = (
            W_AVG_SIM       * avg_sim
            + W_CHUNK_SUPPORT * chunk_support
            + W_COVERAGE      * coverage
            + W_TOP_BONUS     * top_bonus
        )
        final_score = round(max(0.0, min(1.0, final_score)), 4)

        # ── Check for "no answer" phrases → cap at Low ────────────────────────
        if self._is_no_answer(answer):
            final_score = min(final_score, 0.30)

        label = self._label(final_score)

        logger.debug(
            "Confidence: avg_sim=%.3f chunk_support=%.3f coverage=%.3f top=%.3f → %.3f (%s)",
            avg_sim, chunk_support, coverage, top_bonus, final_score, label,
        )
        return (label, final_score)

    # ──────────────────────────────────────────────────────────────────────────

    def _vocabulary_coverage(self, chunks: list[dict], answer: str) -> float:
        """
        Fraction of meaningful answer words that also appear in the context chunks.
        Stopwords are excluded so common words don't inflate the score.
        """
        STOPWORDS = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "shall", "can", "need", "dare", "ought",
            "to", "of", "in", "on", "at", "by", "for", "with", "as", "and",
            "or", "but", "if", "not", "this", "that", "it", "its", "from",
            "about", "into", "through", "during", "before", "after", "above",
            "below", "between", "each", "both", "all", "any", "more", "also",
            "than", "then", "so", "because", "which", "who", "what", "when",
            "where", "how", "i", "you", "he", "she", "we", "they", "their",
            "our", "your", "my", "his", "her", "no", "up",
        }

        def clean_words(text: str) -> set:
            tokens = re.findall(r"[a-zA-Z]+", text.lower())
            return {t for t in tokens if t not in STOPWORDS and len(t) > 2}

        answer_words = clean_words(answer)
        if not answer_words:
            return 0.5  # neutral if answer is numbers/symbols only

        context_text = " ".join(c.get("text", "") for c in chunks)
        context_words = clean_words(context_text)

        overlap = answer_words & context_words
        coverage = len(overlap) / len(answer_words)
        return min(1.0, coverage)

    def _is_no_answer(self, answer: str) -> bool:
        """True if the LLM indicated it couldn't find an answer in the document."""
        NO_ANSWER_PHRASES = [
            "does not contain",
            "do not contain",
            "not in the document",
            "not mentioned",
            "not found",
            "no information",
            "cannot answer",
            "no relevant",
            "insufficient information",
            "context extraction mode",
        ]
        lower = answer.lower()
        return any(phrase in lower for phrase in NO_ANSWER_PHRASES)

    @staticmethod
    def _label(score: float) -> str:
        if score < LOW_UPPER:
            return "Low"
        if score < MEDIUM_UPPER:
            return "Medium"
        return "High"
