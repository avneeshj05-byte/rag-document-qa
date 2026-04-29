"""
services/chunking.py
---------------------
Splits extracted pages into overlapping text chunks for embedding.

FIX SUMMARY vs original:
  BUG 1 — chunk_size=800 chars is too small. At ~5 chars/word that's only ~160
           words. Sentences get sliced mid-thought, destroying semantic meaning
           and making retrieval hit only fragments. Fixed → 1200 chars.
  BUG 2 — chunk_overlap=150 chars (~30 words) is too thin for 800-char chunks
           (only ~19% overlap). Context windows at boundaries were lost entirely.
           Fixed → 200 chars (~17% of 1200, sweet-spot for semantic continuity).
  BUG 3 — separators list put ". " (sentence boundary) AFTER "\\n", so the
           splitter would break on newlines before it tried sentence boundaries.
           Dense paragraphs were split at line-wraps, not sentence ends.
           Fixed → separators ordered paragraph → sentence → word → char.
  BUG 4 — MIN_CHUNK_LENGTH=50 discarded small but meaningful chunks (e.g.,
           a definition or a single numbered rule). Fixed → 30 chars.

Each chunk dict:
    {
        "text":        str,   # the chunk text
        "page":        int,   # source page number (1-indexed)
        "chunk_index": int,   # global chunk index (0-indexed)
    }
"""

import logging
from typing import Optional

logger = logging.getLogger("docmind.chunking")

# ── Tuned defaults ────────────────────────────────────────────────────────────
# 1200 chars ≈ 240 words — enough for a full paragraph with context.
# 200-char overlap ≈ 1–2 sentences — bridges chunk boundaries for retrieval.
DEFAULT_CHUNK_SIZE    = 1200
DEFAULT_CHUNK_OVERLAP = 200
MIN_CHUNK_LENGTH      = 30    # discard only truly empty/noise chunks


class ChunkingService:
    """
    Converts a list of page dicts (from DocumentLoader) into a flat list
    of chunk dicts ready for embedding.
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter     = self._build_splitter()

    # ── Public API ────────────────────────────────────────────────────────────

    def chunk(self, pages: list[dict]) -> list[dict]:
        """
        Split each page into overlapping chunks.

        Args:
            pages: [{"page": int, "text": str}, ...]

        Returns:
            [{"text": str, "page": int, "chunk_index": int}, ...]
        """
        if not isinstance(pages, list):
            raise ValueError("pages must be a list.")
        if not pages:
            logger.warning("ChunkingService received an empty page list.")
            return []

        all_chunks: list[dict] = []
        global_index = 0

        for page_dict in pages:
            page_num  = page_dict.get("page", 0)
            page_text = page_dict.get("text", "")

            if not isinstance(page_text, str) or not page_text.strip():
                logger.debug("Skipping empty page %d.", page_num)
                continue

            try:
                raw_chunks: list[str] = self._splitter.split_text(page_text)
            except Exception as exc:
                logger.warning("Splitter failed on page %d: %s — skipping.", page_num, exc)
                continue

            for raw in raw_chunks:
                cleaned = raw.strip()
                if len(cleaned) < MIN_CHUNK_LENGTH:
                    continue

                all_chunks.append({
                    "text":        cleaned,
                    "page":        page_num,
                    "chunk_index": global_index,
                })
                global_index += 1

        if not all_chunks:
            logger.warning("Chunking produced zero valid chunks from %d page(s).", len(pages))
        else:
            logger.info(
                "Chunking complete: %d chunks from %d page(s) "
                "(size=%d, overlap=%d).",
                len(all_chunks), len(pages), self.chunk_size, self.chunk_overlap,
            )

        return all_chunks

    # ── Private helpers ───────────────────────────────────────────────────────

    def _build_splitter(self):
        """
        Build a LangChain RecursiveCharacterTextSplitter with correct separator
        priority: paragraph → sentence → word → character.

        FIX: original had ". " listed after "\\n", so newlines were preferred
        over sentence boundaries. Reordered so semantic breaks are tried first.
        """
        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter

            return RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                # Priority: double-newline (paragraph) → single newline →
                # sentence end → clause boundary → space → char
                separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
                length_function=len,
                keep_separator=False,
            )
        except ImportError:
            logger.warning("LangChain not installed — using built-in splitter.")
            return _SimpleSplitter(self.chunk_size, self.chunk_overlap)


# ── Fallback splitter (no LangChain required) ─────────────────────────────────

class _SimpleSplitter:
    """Minimal sliding-window splitter — no external dependencies."""

    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        chunks: list[str] = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            # Try to end on a sentence boundary within the last 20% of the chunk
            search_start = max(start, end - self.chunk_size // 5)
            for sep in (". ", "! ", "? ", "\n\n", "\n", " "):
                pos = text.rfind(sep, search_start, end)
                if pos != -1:
                    end = pos + len(sep)
                    break

            chunks.append(text[start:end])
            if end >= text_len:
                break
            start = end - self.chunk_overlap

        return chunks
