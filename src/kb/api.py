"""FastAPI serving layer for the knowledge base.

Endpoints:
    GET  /health        -- liveness check
    POST /chat          -- ask a question, get a grounded answer + citations
    POST /ingest        -- add a document (raw text or an uploaded file)
    GET  /              -- serves the single-page chat UI (web/index.html)

Runs locally with uvicorn and, wrapped by Mangum, as an AWS Lambda behind API
Gateway (Phase 6). The same app object serves both — no code changes to deploy.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import settings
from .ingest import SUPPORTED_EXTENSIONS, ingest_text, load_text_from_bytes
from .rag import answer, answer_to_dict
from .vector_store import ensure_index

app = FastAPI(title="Personal Knowledge Base", version="0.1.0")

# The web UI is served from the same origin, but allow CORS so the page can
# also be opened directly from disk during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def _find_web_dir() -> Path:
    """Locate web/ in both local (src/kb/../../web) and Lambda (kb/web) layouts."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "web",  # local: <root>/web
        here.parent / "web",       # bundled: kb/web (Lambda)
    ]
    for c in candidates:
        if (c / "index.html").exists():
            return c
    return candidates[0]


_WEB_DIR = _find_web_dir()


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)


class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    title: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    """Answer a question with retrieval-augmented generation."""
    result = answer(req.question, top_k=req.top_k)
    return answer_to_dict(result)


@app.post("/ingest")
def ingest_text_endpoint(req: IngestTextRequest) -> dict:
    """Ingest a block of raw text into the knowledge base."""
    ensure_index()
    written = ingest_text(
        req.text, doc_id=req.doc_id, source=f"api:{req.doc_id}", title=req.title
    )
    return {"doc_id": req.doc_id, "chunks": written}


@app.post("/ingest/file")
async def ingest_file_endpoint(file: UploadFile) -> dict:
    """Ingest an uploaded .md/.txt/.pdf file."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type {suffix!r}. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    data = await file.read()
    text = load_text_from_bytes(data, suffix)
    doc_id = Path(file.filename).stem
    ensure_index()
    written = ingest_text(text, doc_id=doc_id, source=f"upload:{file.filename}", title=doc_id)
    return {"doc_id": doc_id, "filename": file.filename, "chunks": written}


@app.get("/")
def index() -> FileResponse:
    """Serve the chat UI."""
    return FileResponse(_WEB_DIR / "index.html")


# --- AWS Lambda adapter (Phase 6) -------------------------------------------
# Mangum translates API Gateway events <-> ASGI so the exact same `app` runs
# both locally (uvicorn) and on Lambda.
try:
    from mangum import Mangum

    handler = Mangum(app)
except ImportError:  # pragma: no cover - mangum always present in our deps
    handler = None
