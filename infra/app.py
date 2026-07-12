#!/usr/bin/env python3
"""CDK app entry point for the Personal Knowledge Base.

Deploy with:
    cd infra && cdk deploy

The stack is fully self-owning: it creates the S3 Vectors bucket + index, the
raw-docs bucket, the API and ingestion Lambdas, the HTTP API Gateway, and all
IAM. No resources are created or maintained by hand.
"""

import os

import aws_cdk as cdk

from kb_stack import KbStack

app = cdk.App()

KbStack(
    app,
    "PersonalKbStack",
    env=cdk.Environment(
        account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
        # Pin to us-west-2 to match where the KB data + Bedrock models live.
        region=os.environ.get("KB_REGION", "us-west-2"),
    ),
)

app.synth()
