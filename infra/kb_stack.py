"""Personal Knowledge Base — CDK stack (fully self-owning infrastructure).

Resources created and owned here:
    - S3 Vectors bucket + index         (the vector store)
    - Raw-docs S3 bucket                (drop files here to auto-ingest)
    - API Lambda  (FastAPI via Mangum)  + HTTP API Gateway
    - Ingest Lambda (S3 event handler)  triggered by raw-docs uploads
    - Least-privilege IAM for Bedrock + S3 Vectors + S3

Lambda code is packaged with pure-Python dependencies via local bundling — no
Docker required (the project has no native/compiled dependencies).
"""

from __future__ import annotations

import os
from pathlib import Path

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
)
from aws_cdk import aws_apigatewayv2 as apigw
from aws_cdk import aws_apigatewayv2_integrations as apigw_int
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_s3_notifications as s3n
from aws_cdk import aws_s3vectors as s3v
from constructs import Construct

# Project root (…/personal-kb), one level up from infra/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Must match kb.config defaults.
EMBED_DIM = int(os.environ.get("KB_EMBED_DIM", "1024"))
VECTOR_BUCKET_NAME = os.environ.get("KB_VECTOR_BUCKET", "personal-kb-vectors")
VECTOR_INDEX_NAME = os.environ.get("KB_VECTOR_INDEX", "kb-chunks")
RAW_DOCS_BUCKET = os.environ.get("KB_RAW_DOCS_BUCKET", "personal-kb-raw-docs")
CHAT_MODEL_ID = os.environ.get(
    "KB_CHAT_MODEL_ID", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
)


LAMBDA_ASSET_DIR = PROJECT_ROOT / "infra" / "build" / "lambda"


def _lambda_code() -> lambda_.Code:
    """Point at the pre-built Lambda asset directory (no Docker).

    Run `infra/build_lambda.sh` first to populate infra/build/lambda/ with the
    pure-Python deps + the kb package. `cdk deploy` then zips that directory.
    """
    if not LAMBDA_ASSET_DIR.exists():
        raise FileNotFoundError(
            f"Lambda asset not found at {LAMBDA_ASSET_DIR}. "
            "Run infra/build_lambda.sh before cdk synth/deploy."
        )
    return lambda_.Code.from_asset(str(LAMBDA_ASSET_DIR))


class KbStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # --- Vector store: S3 Vectors bucket + index (owned by CDK) ----------
        vector_bucket = s3v.CfnVectorBucket(
            self, "VectorBucket", vector_bucket_name=VECTOR_BUCKET_NAME
        )
        vector_index = s3v.CfnIndex(
            self,
            "VectorIndex",
            index_name=VECTOR_INDEX_NAME,
            vector_bucket_name=VECTOR_BUCKET_NAME,
            data_type="float32",
            dimension=EMBED_DIM,
            distance_metric="cosine",
            metadata_configuration=s3v.CfnIndex.MetadataConfigurationProperty(
                non_filterable_metadata_keys=["text"]
            ),
        )
        vector_index.add_dependency(vector_bucket)

        # --- Raw docs bucket -------------------------------------------------
        raw_docs = s3.Bucket(
            self,
            "RawDocsBucket",
            bucket_name=RAW_DOCS_BUCKET,
            removal_policy=RemovalPolicy.DESTROY,  # learning project: easy teardown
            auto_delete_objects=True,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
        )

        # --- Shared env + code ----------------------------------------------
        common_env = {
            "KB_REGION": self.region,
            "KB_VECTOR_BUCKET": VECTOR_BUCKET_NAME,
            "KB_VECTOR_INDEX": VECTOR_INDEX_NAME,
            "KB_RAW_DOCS_BUCKET": RAW_DOCS_BUCKET,
            "KB_CHAT_MODEL_ID": CHAT_MODEL_ID,
            # CDK owns the index; Lambdas must not try to create it.
            "KB_SKIP_ENSURE_INDEX": "1",
        }
        code = _lambda_code()

        # IAM: Bedrock invoke (embeddings + Claude) — model ARNs are broad here
        # for a personal project; tighten to specific model ARNs in production.
        bedrock_policy = iam.PolicyStatement(
            actions=["bedrock:InvokeModel"],
            resources=["*"],
        )
        # IAM: S3 Vectors data-plane operations on our index.
        s3vectors_policy = iam.PolicyStatement(
            actions=[
                "s3vectors:PutVectors",
                "s3vectors:QueryVectors",
                "s3vectors:GetVectors",
                "s3vectors:ListVectors",
                "s3vectors:DeleteVectors",
                "s3vectors:GetIndex",
                "s3vectors:GetVectorBucket",
            ],
            resources=["*"],
        )

        # --- API Lambda + HTTP API Gateway ----------------------------------
        api_fn = lambda_.Function(
            self,
            "ApiFunction",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="kb.lambda_handlers.api_handler",
            code=code,
            timeout=Duration.seconds(30),
            memory_size=512,
            environment=common_env,
        )
        api_fn.add_to_role_policy(bedrock_policy)
        api_fn.add_to_role_policy(s3vectors_policy)

        http_api = apigw.HttpApi(
            self,
            "HttpApi",
            default_integration=apigw_int.HttpLambdaIntegration("ApiIntegration", api_fn),
        )

        # --- Ingest Lambda (triggered by raw-docs uploads) ------------------
        ingest_fn = lambda_.Function(
            self,
            "IngestFunction",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="kb.lambda_handlers.ingest_handler",
            code=code,
            timeout=Duration.minutes(5),
            memory_size=512,
            environment=common_env,
        )
        ingest_fn.add_to_role_policy(bedrock_policy)
        ingest_fn.add_to_role_policy(s3vectors_policy)
        raw_docs.grant_read(ingest_fn)
        raw_docs.add_event_notification(
            s3.EventType.OBJECT_CREATED, s3n.LambdaDestination(ingest_fn)
        )

        # --- Outputs ---------------------------------------------------------
        CfnOutput(self, "ApiUrl", value=http_api.api_endpoint)
        CfnOutput(self, "RawDocsBucketName", value=raw_docs.bucket_name)
        CfnOutput(self, "VectorBucketName", value=VECTOR_BUCKET_NAME)
