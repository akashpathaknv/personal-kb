"""Amazon S3 Vectors store wrapper.

Thin, purpose-built layer over the `s3vectors` boto3 client covering exactly
what the RAG pipeline needs:

    ensure_index()  -- create the vector bucket + index if they don't exist
    upsert(...)     -- write chunk embeddings (batched, <=500 per PutVectors call)
    query(...)      -- k-NN similarity search, returns hits with metadata + score

Vector item shape (from the API):
    {"key": str, "data": {"float32": [floats]}, "metadata": {...}}
Query returns items shaped:
    {"key": str, "distance": float, "metadata": {...}}

Metadata limits to respect: <=40KB/vector total, filterable <=2KB, <=10
non-filterable keys. We store the chunk text as *non-filterable* metadata so it
comes back with query results (for citations) without bloating the filter index.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

import boto3
from botocore.exceptions import ClientError

from .chunking import Chunk
from .config import Config, settings
from .embeddings import embed_text

# S3 Vectors accepts up to 500 vectors per PutVectors call.
_MAX_BATCH = 500

# Keys stored as non-filterable metadata (returned with results, not indexed
# for filtering). Everything else attached to a chunk stays filterable.
_NON_FILTERABLE_KEYS = ["text"]


@dataclass
class SearchHit:
    key: str
    distance: float
    text: str
    metadata: dict

    @property
    def score(self) -> float:
        """Cosine similarity in [0,1]-ish terms: 1 - cosine distance."""
        return 1.0 - self.distance


@lru_cache(maxsize=1)
def _client(region: str):
    return boto3.client("s3vectors", region_name=region)


def ensure_index(cfg: Config = settings) -> None:
    """Create the vector bucket and index if they don't already exist.

    Idempotent: safe to call on every ingest run. The index dimension and
    distance metric are fixed at creation and must match `cfg`.

    Skipped entirely when `cfg.skip_ensure_index` is set — used in the deployed
    stack where CDK owns the vector bucket/index (single source of truth).
    """
    if cfg.skip_ensure_index:
        return

    client = _client(cfg.region)

    # 1. Vector bucket
    try:
        client.get_vector_bucket(vectorBucketName=cfg.vector_bucket_name)
    except ClientError as e:
        if e.response["Error"]["Code"] in ("NotFoundException", "ResourceNotFoundException"):
            client.create_vector_bucket(vectorBucketName=cfg.vector_bucket_name)
        else:
            raise

    # 2. Index
    try:
        client.get_index(
            vectorBucketName=cfg.vector_bucket_name,
            indexName=cfg.vector_index_name,
        )
    except ClientError as e:
        if e.response["Error"]["Code"] in ("NotFoundException", "ResourceNotFoundException"):
            client.create_index(
                vectorBucketName=cfg.vector_bucket_name,
                indexName=cfg.vector_index_name,
                dataType="float32",
                dimension=cfg.embed_dim,
                distanceMetric=cfg.distance_metric,
                metadataConfiguration={"nonFilterableMetadataKeys": _NON_FILTERABLE_KEYS},
            )
        else:
            raise


def _chunk_to_vector(chunk: Chunk, embedding: Sequence[float]) -> dict:
    """Build a PutVectors item from a chunk + its embedding."""
    metadata = {
        "text": chunk.text,  # non-filterable: returned for citations
        "doc_id": chunk.doc_id,
        "chunk_index": chunk.chunk_index,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
    }
    # Merge ingest-time extras (title, source path, ...) as filterable metadata.
    for k, v in chunk.metadata.items():
        metadata.setdefault(k, v)

    return {
        "key": chunk.key,
        "data": {"float32": list(embedding)},
        "metadata": metadata,
    }


def _batched(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def upsert(
    chunks: Sequence[Chunk],
    embeddings: Sequence[Sequence[float]],
    cfg: Config = settings,
) -> int:
    """Write chunk embeddings to the index. Returns the number written.

    Keys are stable (`doc_id#chunk_index`), so re-ingesting a document
    overwrites its previous vectors rather than duplicating them.
    """
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must be the same length")
    if not chunks:
        return 0

    client = _client(cfg.region)
    vectors = [_chunk_to_vector(c, e) for c, e in zip(chunks, embeddings)]

    written = 0
    for batch in _batched(vectors, _MAX_BATCH):
        client.put_vectors(
            vectorBucketName=cfg.vector_bucket_name,
            indexName=cfg.vector_index_name,
            vectors=batch,
        )
        written += len(batch)
    return written


def query(
    text: str,
    top_k: int | None = None,
    filter: dict | None = None,
    cfg: Config = settings,
) -> list[SearchHit]:
    """Embed `text` and return the `top_k` nearest chunks."""
    k = top_k or cfg.top_k
    query_embedding = embed_text(text, cfg)

    params = {
        "vectorBucketName": cfg.vector_bucket_name,
        "indexName": cfg.vector_index_name,
        "topK": k,
        "queryVector": {"float32": query_embedding},
        "returnMetadata": True,
        "returnDistance": True,
    }
    if filter:
        params["filter"] = filter

    response = _client(cfg.region).query_vectors(**params)

    hits: list[SearchHit] = []
    for item in response.get("vectors", []):
        md = item.get("metadata", {}) or {}
        hits.append(
            SearchHit(
                key=item["key"],
                distance=item.get("distance", 0.0),
                text=md.get("text", ""),
                metadata=md,
            )
        )
    return hits
