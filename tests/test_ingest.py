"""Unit tests for the ingestion pipeline. No AWS required.

We stub embed_batch + upsert to exercise chunk/embed/upsert wiring offline,
and test the loaders (md/txt, and the S3 key -> handler path) directly.
"""

from __future__ import annotations

from pathlib import Path

from kb import ingest
from kb.ingest import load_text, load_text_from_bytes


def test_load_md_and_txt(tmp_path: Path):
    md = tmp_path / "note.md"
    md.write_text("# Title\n\nsome content", encoding="utf-8")
    assert "some content" in load_text(md)

    txt = tmp_path / "plain.txt"
    txt.write_text("just text", encoding="utf-8")
    assert load_text(txt) == "just text"


def test_load_unsupported_type_raises(tmp_path: Path):
    bad = tmp_path / "image.png"
    bad.write_bytes(b"\x89PNG")
    try:
        load_text(bad)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_load_text_from_bytes_txt():
    assert load_text_from_bytes(b"hello bytes", ".txt") == "hello bytes"


def test_ingest_text_chunks_embeds_upserts(monkeypatch):
    captured = {}

    def fake_embed_batch(texts, cfg=None):
        captured["n_texts"] = len(texts)
        return [[0.0] * 4 for _ in texts]

    def fake_upsert(chunks, embeddings, cfg=None):
        captured["n_chunks"] = len(chunks)
        captured["source"] = chunks[0].metadata.get("source")
        return len(chunks)

    monkeypatch.setattr(ingest, "embed_batch", fake_embed_batch)
    monkeypatch.setattr(ingest, "upsert", fake_upsert)

    written = ingest.ingest_text(
        "hello world content", doc_id="d", source="notes/d.md", title="D"
    )
    assert written == captured["n_chunks"] >= 1
    assert captured["n_texts"] == captured["n_chunks"]
    assert captured["source"] == "notes/d.md"


def test_ingest_text_empty_is_noop(monkeypatch):
    monkeypatch.setattr(ingest, "embed_batch", lambda *a, **k: [])
    monkeypatch.setattr(ingest, "upsert", lambda *a, **k: 0)
    assert ingest.ingest_text("   ", doc_id="d", source="s") == 0


def test_s3_event_handler_routes_object(monkeypatch):
    # Fake S3 client returning bytes for the requested key.
    class _Body:
        def read(self):
            return b"content from s3 object"

    class _S3:
        def get_object(self, Bucket, Key):
            assert Bucket == "raw-bucket"
            assert Key == "folder/my note.txt"  # url-decoded
            return {"Body": _Body()}

    import boto3

    monkeypatch.setattr(boto3, "client", lambda *a, **k: _S3())
    monkeypatch.setattr(ingest, "ensure_index", lambda *a, **k: None)
    monkeypatch.setattr(ingest, "ingest_text", lambda *a, **k: 3)

    event = {
        "Records": [
            {"s3": {"bucket": {"name": "raw-bucket"}, "object": {"key": "folder/my+note.txt"}}}
        ]
    }
    out = ingest.s3_event_handler(event)
    assert out["ingested"][0]["chunks"] == 3
