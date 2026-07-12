"""Amazon Bedrock Titan Text Embeddings V2 wrapper.

Turns text into normalized float vectors. We request `normalize=true` so the
vectors are unit-length, which pairs naturally with cosine distance in the
S3 Vectors index.

Titan V2 has no batch endpoint on InvokeModel (one text per call), so
`embed_batch` simply loops. Bedrock Batch exists for large offline jobs but is
out of scope for this learning project.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Sequence

import boto3

from .config import Config, settings


@lru_cache(maxsize=1)
def _client(region: str):
    return boto3.client("bedrock-runtime", region_name=region)


def embed_text(text: str, cfg: Config = settings) -> list[float]:
    """Embed a single string, returning a `cfg.embed_dim`-length float vector."""
    if not text or not text.strip():
        raise ValueError("Cannot embed empty text")

    body = json.dumps(
        {
            "inputText": text,
            "dimensions": cfg.embed_dim,
            "normalize": True,
        }
    )
    response = _client(cfg.region).invoke_model(
        modelId=cfg.embed_model_id,
        accept="application/json",
        contentType="application/json",
        body=body,
    )
    payload = json.loads(response["body"].read())
    return payload["embedding"]


def embed_batch(texts: Sequence[str], cfg: Config = settings) -> list[list[float]]:
    """Embed many strings. Titan V2 is one-text-per-call, so we loop."""
    return [embed_text(t, cfg) for t in texts]
