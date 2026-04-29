"""
api/routers.py
--------------
All HTTP endpoints for DocMind.

FIX SUMMARY vs original:
  BUG 1 — QueryRequest had no chat_history field. Every request was stateless.
           The frontend had no way to send conversation context.
           Fixed → QueryRequest now accepts optional chat_history.

  BUG 2 — retrieve() was called with top_k=5 hardcoded, ignoring the improved
           retriever defaults and giving no room for filtering.
           Fixed → top_k=6, passes chat_history for query expansion.

  BUG 3 — LLMHandler.generate() was called without chat_history, so multi-turn
           conversations were broken even if the client sent history.
           Fixed → chat_history is threaded through the entire pipeline.

  BUG 4 — Sources were truncated to 400 chars without reason. The frontend uses
           source text to show the user what the answer is grounded in.
           Fixed → 600 chars (covers most complete sentences/paragraphs).

  BUG 5 — No score exposed in SourceReference. Frontend couldn't surface
           per-source relevance to the user.
           Fixed → SourceReference includes score field.

Endpoints:
  POST /api/upload  — accept PDF or plain-text, chunk + embed
  POST /api/query   — ask a question with optional chat history
  GET  /api/status  — index statistics
  DELETE /api/reset — wipe the index
"""

import logging
import traceback

from fastapi import APIRouter, File, Request, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from services.document_loader import DocumentLoader
from services.chunking import ChunkingService
from services.embedding import EmbeddingService
from services.retriever import RetrieverService
from services.llm_handler import LLMHandler
from services.confidence_engine import ConfidenceEngine

logger = logging.getLogger("docmind.routers")
router = APIRouter()


# ── Pydantic models ───────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    """A single turn in the conversation history."""
    role: str    = Field(..., description="'user' or 'assistant'")
    content: str = Field(..., description="Message text")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Question to ask")
    # Optional: send prior turns so the backend can maintain context.
    # Format: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]
    chat_history: list[ChatMessage] = Field(
        default_factory=list,
        description="Prior conversation turns for multi-turn support",
    )


class SourceReference(BaseModel):
    text:        str
    page:        int
    chunk_index: int
    score:       float = Field(0.0, description="Cosine similarity score (0–1)")


class QueryResponse(BaseModel):
    answer:           str
    confidence:       str    # "Low" | "Medium" | "High"
    confidence_score: float  # 0.0 – 1.0
    sources:          list[SourceReference]


class UploadResponse(BaseModel):
    success:         bool
    filename:        str
    pages_extracted: int
    chunks_created:  int
    message:         str


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_vector_store(request: Request):
    vs = getattr(request.app.state, "vector_store", None)
    if vs is None:
        raise HTTPException(status_code=500, detail="VectorStoreService not initialised.")
    return vs


# ── POST /api/upload ──────────────────────────────────────────────────────────

@router.post("/upload", response_model=UploadResponse, tags=["documents"])
async def upload_document(request: Request, file: UploadFile = File(...)):
    """
    Accept a PDF or plain-text file.
    Pipeline: bytes → extract text → chunk → embed → store in FAISS.
    """
    logger.info("Upload: %s (%s)", file.filename, file.content_type)

    filename_lower = (file.filename or "").lower()
    is_pdf  = filename_lower.endswith(".pdf")
    is_text = filename_lower.endswith((".txt", ".md", ".markdown"))

    if not (is_pdf or is_text):
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a PDF or plain-text (.txt / .md) file.",
        )

    try:
        raw_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read file: {exc}")

    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Extract
    try:
        pages = DocumentLoader().extract(raw_bytes, filename=file.filename or "document")
    except Exception as exc:
        logger.error("Extraction failed: %s\n%s", exc, traceback.format_exc())
        raise HTTPException(status_code=422, detail=f"Text extraction failed: {exc}")

    if not pages:
        raise HTTPException(
            status_code=422,
            detail="No text extracted. File may be empty or image-only.",
        )

    # Chunk
    try:
        chunks = ChunkingService().chunk(pages)
    except Exception as exc:
        logger.error("Chunking failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Chunking failed: {exc}")

    if not chunks:
        raise HTTPException(status_code=422, detail="Document produced no usable chunks.")

    # Embed + store
    # AUTO-RESET: wipe any previously indexed document before adding the new one.
    # This enforces one-active-document-at-a-time and prevents old chunks from
    # contaminating answers about the newly uploaded file.
    try:
        embedder     = EmbeddingService()
        vector_store = _get_vector_store(request)
        vector_store.reset()                        # ← clear old data first
        vector_store.add_chunks(chunks, embedder)
    except Exception as exc:
        logger.error("Embedding/indexing failed: %s\n%s", exc, traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Embedding failed: {exc}")

    fname = file.filename or "unknown"
    logger.info("Indexed '%s': %d pages → %d chunks.", fname, len(pages), len(chunks))

    # Track which document is active so /status can report it cleanly
    request.app.state.active_document = fname

    return UploadResponse(
        success=True,
        filename=fname,
        pages_extracted=len(pages),
        chunks_created=len(chunks),
        message=f"Document processed: {len(chunks)} chunks indexed.",
    )


# ── POST /api/query ───────────────────────────────────────────────────────────

@router.post("/query", response_model=QueryResponse, tags=["query"])
async def query_document(request: Request, body: QueryRequest):
    """
    Accept a question (with optional chat history).
    Pipeline: embed → retrieve → generate → confidence score.
    """
    query        = body.query.strip()
    chat_history = [m.model_dump() for m in body.chat_history]

    logger.info(
        "Query: '%s' | history_turns=%d", query[:120], len(chat_history)
    )

    vector_store = _get_vector_store(request)

    if not vector_store.has_documents():
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded yet. Upload a document first.",
        )

    # Embed
    try:
        embedder        = EmbeddingService()
        query_embedding = embedder.embed_query(query)
    except Exception as exc:
        logger.error("Query embedding failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Query embedding failed: {exc}")

    # Retrieve — pass chat_history for query expansion on follow-up questions
    try:
        retriever = RetrieverService(vector_store, embedder)
        retrieved = retriever.retrieve(query, top_k=6, chat_history=chat_history)
    except Exception as exc:
        logger.error("Retrieval failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}")

    if not retrieved:
        return QueryResponse(
            answer=(
                "No relevant content was found in the uploaded document "
                "for your question. Try rephrasing or check that the "
                "document covers this topic."
            ),
            confidence="Low",
            confidence_score=0.0,
            sources=[],
        )

    # Generate — pass chat_history for multi-turn coherence
    try:
        answer = LLMHandler().generate(
            query=query,
            retrieved_chunks=retrieved,
            chat_history=chat_history,
        )
    except Exception as exc:
        logger.error("LLM generation failed: %s\n%s", exc, traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Answer generation failed: {exc}")

    # Confidence
    try:
        label, score = ConfidenceEngine().score(retrieved, answer)
    except Exception as exc:
        logger.warning("Confidence scoring failed (defaults): %s", exc)
        label, score = "Low", 0.0

    # Sources (600 chars keeps most full paragraphs intact)
    sources = [
        SourceReference(
            text=chunk.get("text", "")[:600],
            page=chunk.get("page", 0),
            chunk_index=chunk.get("chunk_index", 0),
            score=round(float(chunk.get("score", 0.0)), 4),
        )
        for chunk in retrieved
    ]

    logger.info(
        "Answered | confidence=%s (%.2f) | sources=%d", label, score, len(sources)
    )
    return QueryResponse(
        answer=answer,
        confidence=label,
        confidence_score=round(score, 4),
        sources=sources,
    )


# ── GET /api/status ───────────────────────────────────────────────────────────

@router.get("/status", tags=["documents"])
async def status(request: Request):
    """
    Return index statistics.
    Includes active_document and ready_for_upload so the frontend
    can show correct state without relying on its own local flags.
    """
    vs             = _get_vector_store(request)
    count          = vs.chunk_count()
    active_doc     = getattr(request.app.state, "active_document", None)
    has_docs       = count > 0
    return {
        "indexed_chunks":   count,
        "has_documents":    has_docs,
        "active_document":  active_doc,          # filename currently indexed, or null
        "ready_for_upload": True,                # always true — upload auto-resets
        "message":          (
            f"{active_doc!r} indexed ({count} chunks)."
            if has_docs else
            "No document indexed. Upload a file to begin."
        ),
    }


# ── POST /api/reset ──────────────────────────────────────────────────────────
# Also keep DELETE /api/reset so any existing integrations don't break.

async def _do_reset(request: Request) -> dict:
    """Shared reset logic: clears FAISS index and any active-document metadata."""
    vs = _get_vector_store(request)
    vs.reset()
    # Also clear the active-document record stored on app state
    request.app.state.active_document = None
    logger.info("Vector store reset — ready for fresh upload.")
    return {"success": True, "message": "Index cleared. Ready for a new document upload."}


@router.post("/reset", tags=["documents"])
async def reset_index_post(request: Request):
    """
    Clear the FAISS index and active-document state.
    Accepts POST so it works from plain fetch() / forms without CORS preflight issues.
    """
    return await _do_reset(request)


@router.delete("/reset", tags=["documents"])
async def reset_index_delete(request: Request):
    """Same as POST /reset — kept for backward compatibility."""
    return await _do_reset(request)
