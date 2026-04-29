"""
DocMind — RAG Backend
Entry point: starts FastAPI server with CORS, routers, and lifecycle hooks.
"""

import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import router
from services.vector_store import VectorStoreService

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("docmind.main")

# ---------------------------------------------------------------------------
# Lifespan — runs once on startup / shutdown
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared services on startup, clean up on shutdown."""
    logger.info("DocMind backend starting …")

    # Ensure upload and vectorstore directories exist
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("vectorstore", exist_ok=True)

    # Attach a single VectorStoreService instance to app state
    app.state.vector_store    = VectorStoreService()
    app.state.active_document = None   # filename of currently indexed doc; None = empty
    logger.info("VectorStoreService initialised.")

    yield  # ← server is live here

    logger.info("DocMind backend shutting down.")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="DocMind — AI Document Q&A",
    description="RAG backend: upload documents, ask questions, get grounded answers.",
    version="1.0.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# CORS — allow frontend dev servers (Vite :5173, CRA :3000) and production
# ---------------------------------------------------------------------------
allowed_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
app.include_router(router, prefix="/api")


# ---------------------------------------------------------------------------
# Health check (root)
# ---------------------------------------------------------------------------
@app.get("/", tags=["health"])
async def root():
    return {"status": "ok", "service": "DocMind RAG Backend", "version": "1.0.0"}


@app.get("/health", tags=["health"])
async def health():
    return {"status": "healthy"}
