"""Ingestion pipeline: load -> chunk -> embed -> upsert.

One core function, `ingest_document`, does the actual work. Two entry points
feed it:

    main()          -- CLI (`kb-ingest <folder>`): bulk-load local files.
    s3_event_handler -- Lambda: fires when a file lands in the raw-docs bucket.

Supported formats: .md, .txt, .pdf. PDFs are extracted with pypdf.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from urllib.parse import unquote_plus

from .chunking import chunk_text
from .config import Config, settings
from .embeddings import embed_batch
from .vector_store import ensure_index, upsert

# Extensions we know how to read.
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


def load_text(path: Path) -> str:
    """Extract plain text from a supported file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix in (".md", ".txt"):
        return path.read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"Unsupported file type: {suffix}")


def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n\n".join(pages)


def load_text_from_bytes(data: bytes, suffix: str) -> str:
    """Extract text from raw bytes (used by the S3 handler)."""
    suffix = suffix.lower()
    if suffix == ".pdf":
        import io

        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((p.extract_text() or "") for p in reader.pages)
    if suffix in (".md", ".txt"):
        return data.decode("utf-8", errors="replace")
    raise ValueError(f"Unsupported file type: {suffix}")


def ingest_text(
    text: str,
    doc_id: str,
    source: str,
    title: str | None = None,
    cfg: Config = settings,
) -> int:
    """Chunk, embed, and upsert a block of text. Returns chunks written."""
    if not text.strip():
        return 0
    chunks = chunk_text(
        text,
        doc_id=doc_id,
        cfg=cfg,
        extra_metadata={"source": source, "title": title or doc_id},
    )
    if not chunks:
        return 0
    embeddings = embed_batch([c.text for c in chunks], cfg=cfg)
    return upsert(chunks, embeddings, cfg=cfg)


def ingest_document(path: Path, cfg: Config = settings) -> int:
    """Ingest a single local file. Returns the number of chunks written."""
    text = load_text(path)
    # doc_id is the path stem; stable so re-ingesting overwrites prior chunks.
    return ingest_text(
        text, doc_id=path.stem, source=str(path), title=path.stem, cfg=cfg
    )


def ingest_folder(folder: Path, cfg: Config = settings) -> tuple[int, int]:
    """Ingest every supported file under `folder` (recursively).

    Returns (files_ingested, total_chunks).
    """
    ensure_index(cfg)
    files = 0
    total_chunks = 0
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            written = ingest_document(path, cfg=cfg)
            print(f"  {path}: {written} chunk(s)")
            files += 1
            total_chunks += written
    return files, total_chunks


def s3_event_handler(event: dict, context=None) -> dict:
    """Lambda entry point: ingest objects from S3 put events.

    Wired up in Phase 6 so dropping a file in the raw-docs bucket auto-ingests
    it. Reads each object, extracts text, and upserts its chunks.
    """
    import boto3

    s3 = boto3.client("s3", region_name=settings.region)
    ensure_index(settings)

    results = []
    for record in event.get("Records", []):
        bucket = record["s3"]["bucket"]["name"]
        key = unquote_plus(record["s3"]["object"]["key"])
        suffix = Path(key).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            results.append({"key": key, "skipped": "unsupported type"})
            continue

        data = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        text = load_text_from_bytes(data, suffix)
        doc_id = Path(key).stem
        written = ingest_text(text, doc_id=doc_id, source=f"s3://{bucket}/{key}", title=doc_id)
        results.append({"key": key, "chunks": written})

    return {"ingested": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kb-ingest", description="Ingest documents into the knowledge base."
    )
    parser.add_argument("path", help="File or folder to ingest (.md/.txt/.pdf)")
    args = parser.parse_args(argv)

    target = Path(args.path)
    if not target.exists():
        print(f"Path not found: {target}", file=sys.stderr)
        return 1

    if target.is_file():
        ensure_index()
        written = ingest_document(target)
        print(f"Ingested {target}: {written} chunk(s)")
    else:
        files, total = ingest_folder(target)
        print(f"\nDone. {files} file(s), {total} chunk(s) in the index.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
