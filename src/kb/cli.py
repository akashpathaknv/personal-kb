"""Command-line query interface — the Phase 1 milestone.

Usage:
    kb-query "what did I write about X?"
    kb-query --top-k 8 "another question"

Embeds the query, runs a similarity search against the S3 Vectors index, and
prints the nearest chunks with their similarity scores and sources. This proves
the vector loop end-to-end before any RAG/generation layer is added.
"""

from __future__ import annotations

import argparse
import sys

from .config import settings
from .vector_store import query


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kb-query", description="Search the knowledge base.")
    parser.add_argument("question", help="Natural-language query")
    parser.add_argument("--top-k", type=int, default=settings.top_k, help="Number of results")
    args = parser.parse_args(argv)

    hits = query(args.question, top_k=args.top_k)
    if not hits:
        print("No results. Have you ingested any documents yet? (kb-ingest <folder>)")
        return 1

    print(f"\nTop {len(hits)} results for: {args.question!r}\n")
    for rank, hit in enumerate(hits, 1):
        source = hit.metadata.get("source") or hit.metadata.get("doc_id", "?")
        preview = hit.text.replace("\n", " ")
        if len(preview) > 200:
            preview = preview[:200] + "…"
        print(f"[{rank}] score={hit.score:.3f}  source={source}  chunk={hit.key}")
        print(f"    {preview}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
