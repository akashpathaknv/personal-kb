"""Retrieval-augmented generation: turn a question into a grounded answer.

Pipeline:
    1. Retrieve the top-k nearest chunks for the question (vector_store.query).
    2. Assemble a prompt that puts those chunks in front of the model as the
       *only* allowed source of truth, each tagged with a citation marker.
    3. Call Claude via the Bedrock Converse API.
    4. Return the answer text plus the list of sources that were provided.

The grounding discipline lives in the system prompt: the model must answer only
from the supplied context and say so explicitly when the context doesn't cover
the question. This is what separates RAG from "the model just knows things."
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

import boto3

from .config import Config, settings
from .vector_store import SearchHit, query

_SYSTEM_PROMPT = """You are a precise assistant answering questions about a \
user's personal knowledge base.

Rules:
- Answer ONLY using the numbered context passages provided in the user message.
- Cite the passages you used with their bracketed numbers, e.g. [1] or [2][3].
- If the context does not contain the answer, reply exactly: "I don't have \
information about that in the knowledge base." Do not use outside knowledge.
- Be concise and factual. Do not invent sources or details."""


@dataclass
class Citation:
    marker: int  # the [n] shown to the model
    key: str  # chunk key, e.g. "coffee#0"
    source: str  # human-readable source (path/title/doc_id)
    score: float
    text: str


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    # Whether retrieval returned anything at all (useful for the API layer).
    grounded: bool = True


@lru_cache(maxsize=1)
def _client(region: str):
    return boto3.client("bedrock-runtime", region_name=region)


def _format_context(hits: list[SearchHit]) -> tuple[str, list[Citation]]:
    """Render retrieved hits as numbered passages and build citation records."""
    lines: list[str] = []
    citations: list[Citation] = []
    for i, hit in enumerate(hits, start=1):
        source = hit.metadata.get("source") or hit.metadata.get("title") or hit.metadata.get("doc_id", hit.key)
        lines.append(f"[{i}] (source: {source})\n{hit.text}")
        citations.append(
            Citation(marker=i, key=hit.key, source=source, score=hit.score, text=hit.text)
        )
    return "\n\n".join(lines), citations


def _build_user_message(question: str, context: str) -> str:
    return (
        f"Context passages:\n\n{context}\n\n"
        f"---\nQuestion: {question}\n\n"
        f"Answer using only the passages above, citing them with [n] markers."
    )


def answer(
    question: str,
    top_k: int | None = None,
    filter: dict | None = None,
    cfg: Config = settings,
) -> Answer:
    """Answer `question` with retrieval-augmented generation."""
    hits = query(question, top_k=top_k, filter=filter, cfg=cfg)

    if not hits:
        return Answer(
            question=question,
            text="I don't have information about that in the knowledge base.",
            citations=[],
            grounded=False,
        )

    context, citations = _format_context(hits)
    user_message = _build_user_message(question, context)

    response = _client(cfg.region).converse(
        modelId=cfg.chat_model_id,
        system=[{"text": _SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": user_message}]}],
        inferenceConfig={"maxTokens": 1024, "temperature": 0.0},
    )

    text = response["output"]["message"]["content"][0]["text"].strip()

    return Answer(question=question, text=text, citations=citations, grounded=True)


def answer_to_dict(ans: Answer) -> dict:
    """Serialize an Answer for JSON APIs (Phase 4) and MCP tools (Phase 5)."""
    return {
        "question": ans.question,
        "answer": ans.text,
        "grounded": ans.grounded,
        "citations": [
            {
                "marker": c.marker,
                "key": c.key,
                "source": c.source,
                "score": round(c.score, 4),
            }
            for c in ans.citations
        ],
    }


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "how hot should the water be for pour over?"
    result = answer(q)
    print(json.dumps(answer_to_dict(result), indent=2))
    print("\n--- Answer ---\n" + result.text)
