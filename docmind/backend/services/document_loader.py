"""
services/document_loader.py
----------------------------
Extracts text from uploaded documents (PDF or plain-text).

Returns a list of page dicts:
    [{"page": 1, "text": "..."}, {"page": 2, "text": "..."}, ...]

Design principles:
  • Never crashes on corrupt/empty files — always raises descriptive exceptions.
  • PDF pages with no selectable text are silently skipped (scanned-only PDFs).
  • Uses PyMuPDF (fitz) as primary PDF engine; falls back to pdfplumber.
"""

import io
import logging
from typing import Union

logger = logging.getLogger("docmind.document_loader")


class DocumentLoader:
    """
    Handles text extraction for PDF and plain-text files.
    Call:  pages = DocumentLoader().extract(raw_bytes, filename="report.pdf")
    """

    def extract(self, raw_bytes: bytes, filename: str = "document") -> list[dict]:
        """
        Dispatch to the correct extractor based on file extension.

        Returns:
            List of {"page": int, "text": str} dicts — never empty strings.

        Raises:
            ValueError  — no text could be extracted.
            RuntimeError — extraction library error.
        """
        if not raw_bytes:
            raise ValueError("File is empty (zero bytes).")

        fname_lower = filename.lower()

        if fname_lower.endswith(".pdf"):
            pages = self._extract_pdf(raw_bytes, filename)
        elif fname_lower.endswith((".txt", ".md", ".markdown")):
            pages = self._extract_text(raw_bytes, filename)
        else:
            # Attempt PDF first, fall back to plain-text
            try:
                pages = self._extract_pdf(raw_bytes, filename)
            except Exception:
                pages = self._extract_text(raw_bytes, filename)

        # Filter out pages that yielded only whitespace
        pages = [p for p in pages if p.get("text", "").strip()]

        if not pages:
            raise ValueError(
                "No readable text found in the document. "
                "If this is a scanned PDF, OCR pre-processing is required."
            )

        logger.info("Extracted %d non-empty pages from '%s'.", len(pages), filename)
        return pages

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _extract_pdf(self, raw_bytes: bytes, filename: str) -> list[dict]:
        """
        Extract text from a PDF using PyMuPDF (fitz).
        Falls back to pdfplumber if PyMuPDF returns nothing useful.
        """
        pages: list[dict] = []

        # ── Primary: PyMuPDF ─────────────────────────────────────────────────
        try:
            import fitz  # PyMuPDF

            with fitz.open(stream=raw_bytes, filetype="pdf") as doc:
                if doc.page_count == 0:
                    raise ValueError("PDF has zero pages.")

                for page_num in range(doc.page_count):
                    try:
                        page = doc.load_page(page_num)
                        text = page.get_text("text")          # plain text extraction
                        if text and text.strip():
                            pages.append({
                                "page": page_num + 1,         # 1-indexed for humans
                                "text": text.strip(),
                            })
                    except Exception as pg_exc:
                        logger.warning(
                            "PyMuPDF: skipping page %d in '%s': %s",
                            page_num + 1, filename, pg_exc,
                        )

            if pages:
                logger.debug("PyMuPDF extracted %d pages from '%s'.", len(pages), filename)
                return pages

        except ImportError:
            logger.warning("PyMuPDF (fitz) not installed — trying pdfplumber.")
        except Exception as exc:
            logger.warning("PyMuPDF failed on '%s': %s — trying pdfplumber.", filename, exc)

        # ── Fallback: pdfplumber ─────────────────────────────────────────────
        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
                if not pdf.pages:
                    raise ValueError("pdfplumber: PDF has no pages.")

                for pg in pdf.pages:
                    try:
                        text = pg.extract_text()
                        if text and text.strip():
                            pages.append({
                                "page": pg.page_number,
                                "text": text.strip(),
                            })
                    except Exception as pg_exc:
                        logger.warning(
                            "pdfplumber: skipping page %d in '%s': %s",
                            pg.page_number, filename, pg_exc,
                        )

            if pages:
                logger.debug("pdfplumber extracted %d pages from '%s'.", len(pages), filename)
                return pages

        except ImportError:
            logger.error("Neither PyMuPDF nor pdfplumber is installed.")
            raise RuntimeError(
                "No PDF extraction library available. "
                "Install PyMuPDF: `pip install pymupdf`"
            )
        except Exception as exc:
            raise RuntimeError(f"pdfplumber failed on '{filename}': {exc}") from exc

        # Both extractors ran but produced nothing
        return pages

    def _extract_text(self, raw_bytes: bytes, filename: str) -> list[dict]:
        """
        Decode a plain-text or Markdown file.
        Splits on form-feed characters if present (some tools insert page breaks).
        Returns all content as a single logical 'page' if no page breaks are found.
        """
        for encoding in ("utf-8", "utf-16", "latin-1", "cp1252"):
            try:
                full_text = raw_bytes.decode(encoding)
                break
            except (UnicodeDecodeError, LookupError):
                continue
        else:
            raise ValueError(
                f"Could not decode '{filename}' with any supported encoding "
                "(tried utf-8, utf-16, latin-1, cp1252)."
            )

        if not full_text.strip():
            return []

        # Split on form-feed page separators (\x0c) if the document uses them
        raw_pages = full_text.split("\x0c")
        pages: list[dict] = []

        for idx, page_text in enumerate(raw_pages, start=1):
            cleaned = page_text.strip()
            if cleaned:
                pages.append({"page": idx, "text": cleaned})

        logger.debug("Plain-text loader produced %d page(s) from '%s'.", len(pages), filename)
        return pages
