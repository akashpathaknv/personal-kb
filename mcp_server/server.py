"""MCP server exposing the Personal Knowledge Base as tools.

Runs over stdio and is consumed by an MCP client (Claude Desktop / Claude Code).
It reuses the exact same library layer as the web API — nothing here re-implements
retrieval or generation; the MCP tools are just a second front door onto
`kb.rag` and `kb.ingest`.

Tools:
    search_kb(query, top_k)   -- raw semantic search: returns the nearest chunks
                                 with scores + sources (no LLM involved).
    ask_kb(question, top_k)   -- full RAG: grounded answer + citations.
    ingest_document(text, doc_id, title) -- add text to the knowledge base.

Run locally:
    python mcp_server/server.py          # speaks MCP over stdio

Register in an MCP client — see README for the exact config block.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as a plain script (`python mcp_server/server.py`) by putting the
# project's src/ on the path, so `import kb` works without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from kb.config import settings  # noqa: E402
from kb.ingest import ingest_text  # noqa: E402
from kb.rag import answer, answer_to_dict  # noqa: E402
from kb.vector_store import ensure_index, query  # noqa: E402

mcp = FastMCP("personal-kb")


@mcp.tool()
def search_kb(query_text: str, top_k: int = 5) -> list[dict]:
    """Semantic search over the knowledge base.

    Returns the nearest document chunks to `query_text` with their similarity
    score and source. This is pure retrieval — no language model is invoked —
    so it's the fastest way to see what the KB contains on a topic.
    """
    hits = query(query_text, top_k=top_k)
    return [
        {
            "key": h.key,
            "score": round(h.score, 4),
            "source": h.metadata.get("source", h.key),
            "text": h.text,
        }
        for h in hits
    ]


@mcp.tool()
def ask_kb(question: str, top_k: int = 5) -> dict:
    """Answer a question using retrieval-augmented generation.

    Retrieves the most relevant chunks and has the model produce a grounded
    answer that cites its sources. If the knowledge base doesn't cover the
    question, the answer says so rather than guessing.
    """
    return answer_to_dict(answer(question, top_k=top_k))


@mcp.tool()
def ingest_document(text: str, doc_id: str, title: str | None = None) -> dict:
    """Add a document to the knowledge base.

    `text` is the raw content, `doc_id` a stable identifier (re-ingesting the
    same doc_id overwrites the previous version). Returns the number of chunks
    stored.
    """
    ensure_index()
    written = ingest_text(text, doc_id=doc_id, source=f"mcp:{doc_id}", title=title)
    return {"doc_id": doc_id, "chunks": written, "region": settings.region}


if __name__ == "__main__":
    mcp.run()
