"""Approximate token-aware text chunking with overlap (pure Python).

Chunk size is the single biggest lever on RAG quality. We size chunks by an
*approximate* token budget — using the well-known heuristic of ~4 characters
per token — and split on whitespace boundaries so we never cut a word in half.

This deliberately avoids a real tokenizer (e.g. tiktoken) so the whole project
stays pure Python with no native/compiled dependencies. That keeps Lambda
packaging trivial (zip, no Docker) and costs us nothing meaningful: for slicing
documents into ~500-token pieces, "approximately 500" is entirely sufficient.

Each chunk carries source metadata (doc id, chunk index, char span) so we can
cite exactly where an answer came from later in the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Config, settings

# Rough industry heuristic for English text with typical tokenizers.
CHARS_PER_TOKEN = 4


@dataclass
class Chunk:
    """A single retrievable unit of text plus where it came from."""

    doc_id: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int
    # Free-form extra metadata (title, source path, etc.) attached at ingest time.
    metadata: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        """Stable unique key for this chunk within the vector index."""
        return f"{self.doc_id}#{self.chunk_index}"


def chunk_text(
    text: str,
    doc_id: str,
    cfg: Config = settings,
    extra_metadata: dict | None = None,
) -> list[Chunk]:
    """Split `text` into overlapping character windows sized by an approximate
    token budget, snapping window ends to whitespace so words stay intact.

    Char spans point at real offsets in the original text for precise citations.
    """
    if not text or not text.strip():
        return []

    max_chars = max(1, cfg.chunk_tokens * CHARS_PER_TOKEN)
    overlap_chars = max(0, cfg.chunk_overlap_tokens * CHARS_PER_TOKEN)
    extra = extra_metadata or {}
    n = len(text)

    chunks: list[Chunk] = []
    idx = 0
    start = 0
    while start < n:
        end = min(start + max_chars, n)
        # Snap the end back to the last whitespace so we don't split a word,
        # unless we've already reached the end of the text.
        if end < n:
            ws = text.rfind(" ", start, end)
            if ws > start:
                end = ws

        piece = text[start:end]
        piece_stripped = piece.strip()
        if piece_stripped:
            lead = len(piece) - len(piece.lstrip())
            start_char = start + lead
            end_char = start_char + len(piece_stripped)
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    chunk_index=idx,
                    text=piece_stripped,
                    start_char=start_char,
                    end_char=end_char,
                    metadata=dict(extra),
                )
            )
            idx += 1

        if end >= n:
            break
        # Advance, keeping an overlap window; guarantee forward progress.
        next_start = end - overlap_chars
        start = next_start if next_start > start else end

    return chunks
