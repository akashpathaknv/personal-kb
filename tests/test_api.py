"""API tests using FastAPI's TestClient with the RAG/ingest layers stubbed.

These verify request/response wiring and validation without touching AWS.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from kb import api
from kb.rag import Answer, Citation


@pytest.fixture
def client(monkeypatch):
    def fake_answer(question, top_k=None, filter=None, cfg=None):
        if "france" in question.lower():
            return Answer(question=question, text="I don't have information about that in the knowledge base.", citations=[], grounded=False)
        return Answer(
            question=question,
            text="grounded reply [1]",
            citations=[Citation(marker=1, key="a#0", source="notes/a.md", score=0.9, text="alpha")],
            grounded=True,
        )

    monkeypatch.setattr(api, "answer", fake_answer)
    monkeypatch.setattr(api, "ensure_index", lambda *a, **k: None)
    monkeypatch.setattr(api, "ingest_text", lambda *a, **k: 2)
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_chat_grounded(client):
    r = client.post("/chat", json={"question": "what is X?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "grounded reply [1]"
    assert body["grounded"] is True
    assert body["citations"][0]["source"] == "notes/a.md"


def test_chat_refusal(client):
    body = client.post("/chat", json={"question": "capital of France?"}).json()
    assert body["grounded"] is False
    assert body["citations"] == []


def test_chat_validation_rejects_empty(client):
    assert client.post("/chat", json={"question": ""}).status_code == 422


def test_ingest_text(client):
    r = client.post("/ingest", json={"text": "hello", "doc_id": "d", "title": "D"})
    assert r.json() == {"doc_id": "d", "chunks": 2}


def test_ingest_file_rejects_unsupported(client):
    files = {"file": ("image.png", b"\x89PNG", "image/png")}
    r = client.post("/ingest/file", files=files)
    assert r.status_code == 400
