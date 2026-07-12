"""Lambda entry points for the deployed stack.

Two handlers, both thin adapters over the existing library:

    api_handler    -- API Gateway (HTTP) -> FastAPI app, via Mangum.
    ingest_handler -- S3 put event -> ingest the new object.

CDK points each Lambda function at one of these. The functions run with
KB_SKIP_ENSURE_INDEX=1 because CDK owns the vector bucket/index.
"""

from __future__ import annotations

from .api import handler as _mangum_handler
from .ingest import s3_event_handler


def api_handler(event, context):
    """API Gateway proxy integration -> FastAPI (Mangum ASGI adapter)."""
    return _mangum_handler(event, context)


def ingest_handler(event, context):
    """S3 ObjectCreated event -> chunk/embed/upsert the uploaded document."""
    return s3_event_handler(event, context)
