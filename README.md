# Personal Knowledge Base (RAG)

A hand-built retrieval-augmented-generation "second brain" over your own
documents — a learning project for **MCP**, **vectors/embeddings**, and
**end-to-end AI** on AWS.

- **Embeddings + generation:** Amazon Bedrock (Titan Text Embeddings V2 + Claude)
- **Vector store:** Amazon S3 Vectors
- **Serving:** FastAPI on AWS Lambda + API Gateway
- **Interfaces:** a minimal web chat UI **and** an MCP server (Claude Desktop / Claude Code)
- **Infra:** AWS CDK (Python)

## Layout

```
src/kb/          core library (config, embeddings, chunking, vector_store, ingest, rag)
mcp_server/      MCP server exposing search_kb / ask_kb / ingest_document
web/             single-page chat UI
infra/           AWS CDK app
eval/            retrieval + answer-quality evaluation harness
tests/           unit tests
```

## Quick start (local)

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"

# Ingest a folder of docs (creates the S3 Vectors bucket/index on first run)
kb-ingest ./my-notes

# Ask a question from the CLI
kb-query "what did I write about X?"
```

Requires AWS credentials with Bedrock + S3 Vectors access in `us-east-1`
(configurable via `AWS_REGION`). See `src/kb/config.py` for all settings.

## MCP server

Expose the knowledge base to an MCP client (Claude Desktop / Claude Code) via
three tools: `search_kb` (raw semantic search), `ask_kb` (full RAG answer with
citations), and `ingest_document` (add text).

Run it standalone (speaks MCP over stdio):

```bash
.venv/bin/python mcp_server/server.py
```

### Register in Claude Code

```bash
claude mcp add personal-kb -- /ABSOLUTE/PATH/TO/personal-kb/.venv/bin/python \
  /ABSOLUTE/PATH/TO/personal-kb/mcp_server/server.py
```

### Register in Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "personal-kb": {
      "command": "/ABSOLUTE/PATH/TO/personal-kb/.venv/bin/python",
      "args": ["/ABSOLUTE/PATH/TO/personal-kb/mcp_server/server.py"],
      "env": { "KB_REGION": "us-west-2" }
    }
  }
}
```

Use absolute paths to the venv interpreter so the server has its dependencies.
AWS credentials must be valid in the environment the client launches from.
Then ask Claude: *"search my KB for espresso"* or *"ask my KB what my marathon
pace is"*.

## Deploy to AWS (CDK)

The `infra/` CDK app owns all cloud resources: S3 Vectors bucket + index, a
raw-docs S3 bucket, the API Lambda (FastAPI via Mangum) behind an HTTP API
Gateway, an ingest Lambda triggered by uploads to the raw-docs bucket, and IAM.

No Docker required — the project is pure Python. The Lambda package is
pre-built by a script and zipped by CDK.

```bash
# 1. Build the Lambda asset (deps + kb package + web UI)
bash infra/build_lambda.sh

# 2. Deploy (one-time: `cdk bootstrap` if the account/region isn't bootstrapped)
cd infra
export KB_REGION=us-west-2
export CDK_DEFAULT_ACCOUNT=<your-account-id>
cdk deploy
```

Outputs an `ApiUrl`. Then:

```bash
# Ingest by dropping files in the raw-docs bucket (auto-triggers ingest Lambda)
aws s3 cp notes.md s3://personal-kb-raw-docs/notes.md --region us-west-2

# Or ingest text / chat via the API
curl -X POST "$ApiUrl/chat" -H 'Content-Type: application/json' \
  -d '{"question":"..."}'
```

Open `$ApiUrl/` in a browser for the chat UI. Tear down with `cdk destroy`.

## Status

Built in phases — see `../personal-kb-rag-plan.md` for the full plan.
