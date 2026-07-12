"""Phase 1 milestone: embed a folder of .md files and run similarity queries.

This is a throwaway proof that the vectors core works end-to-end against real
AWS (Bedrock embeddings + S3 Vectors) before we build the RAG/ingest layers.

    python scripts/phase1_milestone.py sample-docs
"""

from __future__ import annotations

import sys
from pathlib import Path

from kb.chunking import chunk_text
from kb.embeddings import embed_batch
from kb.vector_store import ensure_index, query, upsert


def ingest_folder(folder: Path) -> int:
    ensure_index()
    total = 0
    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        doc_id = path.stem
        chunks = chunk_text(
            text, doc_id=doc_id, extra_metadata={"source": str(path), "title": doc_id}
        )
        embeddings = embed_batch([c.text for c in chunks])
        written = upsert(chunks, embeddings)
        print(f"  ingested {path.name}: {written} chunk(s)")
        total += written
    return total


def main() -> int:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "sample-docs")
    print(f"Ingesting {folder} ...")
    total = ingest_folder(folder)
    print(f"Done. {total} chunks in the index.\n")

    for q in [
        "how hot should the water be for pour over?",
        "how far is the weekend long run?",
        "why do we normalize embeddings?",
    ]:
        print(f"Q: {q}")
        hits = query(q, top_k=2)
        for h in hits:
            preview = h.text.replace("\n", " ")[:90]
            print(f"   score={h.score:.3f} [{h.metadata.get('source')}] {preview}…")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
