# DocMind — AI Document Intelligence

A full-stack RAG (Retrieval-Augmented Generation) application.
Upload a PDF or text document, ask questions, and get grounded answers
with source references and a confidence score.

```
docmind/
├── backend/          # FastAPI + Python RAG engine
│   ├── api/          # HTTP route handlers
│   ├── services/     # Chunking, embedding, vector store, LLM, retrieval
│   ├── uploads/      # Runtime file uploads (git-ignored)
│   ├── vectorstore/  # FAISS index files (git-ignored)
│   ├── main.py       # App entry point
│   ├── config.py     # Settings (env-driven)
│   ├── requirements.txt
│   └── .env.example  # Copy → .env and fill values
├── frontend/
│   ├── public/
│   │   └── index.html  # Static HTML/CSS/JS frontend
│   ├── src/
│   │   └── utils/
│   │       └── api.js  # Centralised API helpers (for JS bundler projects)
│   └── .env.example    # Copy → .env.local and fill values
├── .gitignore
├── package.json      # Root workspace — helper scripts
└── README.md
```

---

## Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.10 + |
| pip | latest |
| Node.js | 18 + (only needed for `npm run dev` convenience script) |

---

## Quick Start

### 1 — Clone the repo

```bash
git clone https://github.com/avneeshj05-byte/repo-name.git
cd repo-name
```

### 2 — Configure the backend

```bash
cd backend
cp .env.example .env
# Open .env and add your OPENAI_API_KEY (or leave blank for fallback mode)
```

### 3 — Install backend dependencies

```bash
pip install -r requirements.txt
```

### 4 — Configure the frontend

```bash
cd ../frontend
cp .env.example .env.local
# VITE_API_URL defaults to http://localhost:8000 — change if needed
```

### 5 — Run both servers

**Option A — two terminals (recommended for development)**

```bash
# Terminal 1 — backend
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2 — frontend (static server)
cd frontend
npx serve public -l 3000
```

**Option B — single command (requires Node.js)**

```bash
# From repo root
npm install          # installs concurrently + serve
npm run dev          # starts both servers in parallel
```

Then open **http://localhost:3000** in your browser.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `GET` | `/health` | Health check |
| `POST` | `/api/upload` | Upload a PDF or TXT file |
| `POST` | `/api/query` | Ask a question against indexed documents |
| `GET` | `/api/status` | Vector store / document status |

Interactive docs: **http://localhost:8000/docs**

---

## Environment Variables

### Backend (`backend/.env`)

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | OpenAI key (optional; enables GPT answers) |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `HF_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `HF_LLM_MODEL` | `google/flan-t5-base` | Local LLM fallback |
| `HOST` | `0.0.0.0` | Server bind host |
| `PORT` | `8000` | Server port |
| `CORS_ORIGINS` | `http://localhost:3000,...` | Comma-separated allowed origins |

### Frontend (`frontend/.env.local`)

| Variable | Default | Description |
|----------|---------|-------------|
| `VITE_API_URL` | `http://localhost:8000` | Backend base URL |

---

## Security Notes

- **Never commit `.env` files.** They are listed in `.gitignore`.
- In production, replace `CORS_ORIGINS` with your exact frontend domain.
- Rotate your `OPENAI_API_KEY` if it is ever exposed.
