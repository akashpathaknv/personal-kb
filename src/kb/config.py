"""Central configuration for the Personal Knowledge Base.

Every tunable knob lives here so the rest of the code reads settings from one
place. Values can be overridden via environment variables, which is how the
Lambda functions (Phase 6) will be configured at deploy time without code
changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


@dataclass(frozen=True)
class Config:
    # --- AWS / region ---
    # Pinned default so the app resolves the same region regardless of the
    # ambient AWS_REGION in whatever shell launches it. Our S3 Vectors data
    # lives in us-west-2; override with KB_REGION only if you re-create it.
    region: str = _env("KB_REGION", "us-west-2")

    # --- Bedrock models ---
    # Titan Text Embeddings V2: dimensions configurable to 256 / 512 / 1024.
    embed_model_id: str = _env("KB_EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
    # The S3 Vectors index dimension is fixed at creation and MUST match this.
    embed_dim: int = _env_int("KB_EMBED_DIM", 1024)
    # Claude model for generation, invoked via the Bedrock Converse API.
    chat_model_id: str = _env(
        "KB_CHAT_MODEL_ID", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    )

    # --- S3 Vectors ---
    vector_bucket_name: str = _env("KB_VECTOR_BUCKET", "personal-kb-vectors")
    vector_index_name: str = _env("KB_VECTOR_INDEX", "kb-chunks")
    distance_metric: str = _env("KB_DISTANCE_METRIC", "cosine")

    # --- Raw document storage (Phase 3/6) ---
    raw_docs_bucket: str = _env("KB_RAW_DOCS_BUCKET", "personal-kb-raw-docs")

    # --- Chunking ---
    # Approximate token budget per chunk (~4 chars/token heuristic; see
    # chunking.py). ~500 tokens with ~50 token overlap is a solid RAG default;
    # tune via the Phase 7 eval harness.
    chunk_tokens: int = _env_int("KB_CHUNK_TOKENS", 500)
    chunk_overlap_tokens: int = _env_int("KB_CHUNK_OVERLAP_TOKENS", 50)

    # --- Retrieval / generation ---
    top_k: int = _env_int("KB_TOP_K", 5)

    # When the infra is managed by CDK, the vector bucket/index already exist,
    # so the Lambdas set KB_SKIP_ENSURE_INDEX=1 to skip runtime auto-creation.
    # Local dev leaves this unset so ensure_index() creates resources on demand.
    skip_ensure_index: bool = _env("KB_SKIP_ENSURE_INDEX", "") not in ("", "0", "false")


# A module-level singleton is convenient; callers can also build their own.
settings = Config()
