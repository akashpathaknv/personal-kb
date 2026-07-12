"""Unit tests for RAG assembly logic. No AWS required.

We test the deterministic pieces — context formatting, citation records, the
serializer, and the empty-retrieval short-circuit — by stubbing out the vector
search and (where needed) the Bedrock client.
"""

from __future__ import annotations

from kb import rag
from kb.rag import _build_user_message, _format_context, answer, answer_to_dict
from kb.vector_store import SearchHit


def _hit(key, text, source, distance):
    return SearchHit(key=key, distance=distance, text=text, metadata={"source": source})


def test_format_context_numbers_passages_and_builds_citations():
    hits = [
        _hit("a#0", "alpha text", "notes/a.md", 0.1),
        _hit("b#0", "beta text", "notes/b.md", 0.4),
    ]
    context, citations = _format_context(hits)

    assert "[1] (source: notes/a.md)" in context
    assert "alpha text" in context
    assert "[2] (source: notes/b.md)" in context
    assert [c.marker for c in citations] == [1, 2]
    assert citations[0].key == "a#0"
    # score = 1 - distance
    assert abs(citations[0].score - 0.9) < 1e-9


def test_build_user_message_includes_question_and_context():
    msg = _build_user_message("what is X?", "[1] (source: s)\nbody")
    assert "what is X?" in msg
    assert "[1]" in msg
    assert "Context passages" in msg


def test_answer_short_circuits_when_no_hits(monkeypatch):
    # If retrieval returns nothing, we must NOT call the model at all.
    monkeypatch.setattr(rag, "query", lambda *a, **k: [])

    def _boom(*a, **k):
        raise AssertionError("Bedrock should not be called when there are no hits")

    monkeypatch.setattr(rag, "_client", _boom)

    ans = answer("anything")
    assert ans.grounded is False
    assert ans.citations == []
    assert "don't have information" in ans.text


def test_answer_to_dict_shape():
    hits = [_hit("a#0", "alpha", "notes/a.md", 0.2)]

    class _FakeClient:
        def converse(self, **kwargs):
            return {"output": {"message": {"content": [{"text": "grounded reply [1]"}]}}}

    import kb.rag as ragmod

    # Stub retrieval + Bedrock client to exercise the full happy path offline.
    ragmod.query = lambda *a, **k: hits  # type: ignore
    ragmod._client = lambda region: _FakeClient()  # type: ignore

    ans = answer("q?")
    d = answer_to_dict(ans)
    assert d["answer"] == "grounded reply [1]"
    assert d["grounded"] is True
    assert d["citations"][0]["marker"] == 1
    assert d["citations"][0]["source"] == "notes/a.md"
    assert 0.0 <= d["citations"][0]["score"] <= 1.0
