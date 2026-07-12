"""Unit tests for token-aware chunking. No AWS required."""

from __future__ import annotations

from dataclasses import replace

from kb.chunking import chunk_text
from kb.config import settings


def test_empty_text_yields_no_chunks():
    assert chunk_text("", doc_id="doc") == []
    assert chunk_text("   \n  ", doc_id="doc") == []


def test_short_text_is_single_chunk():
    chunks = chunk_text("hello world", doc_id="greeting")
    assert len(chunks) == 1
    c = chunks[0]
    assert c.text == "hello world"
    assert c.doc_id == "greeting"
    assert c.chunk_index == 0
    assert c.key == "greeting#0"


def test_long_text_splits_with_overlap():
    # Small window so we don't need a huge input to force multiple chunks.
    cfg = replace(settings, chunk_tokens=10, chunk_overlap_tokens=3)
    words = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_text(words, doc_id="big", cfg=cfg)

    assert len(chunks) > 1
    # Indices are sequential starting at 0.
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # Keys are unique.
    assert len({c.key for c in chunks}) == len(chunks)
    # Every chunk has non-empty text.
    assert all(c.text.strip() for c in chunks)


def test_extra_metadata_is_attached():
    chunks = chunk_text(
        "some content here",
        doc_id="d",
        extra_metadata={"title": "My Note", "source": "notes/d.md"},
    )
    assert chunks[0].metadata["title"] == "My Note"
    assert chunks[0].metadata["source"] == "notes/d.md"


def test_char_spans_are_within_bounds():
    text = " ".join(f"token{i}" for i in range(100))
    cfg = replace(settings, chunk_tokens=15, chunk_overlap_tokens=5)
    chunks = chunk_text(text, doc_id="spans", cfg=cfg)
    for c in chunks:
        assert 0 <= c.start_char <= len(text)
        assert c.start_char <= c.end_char
