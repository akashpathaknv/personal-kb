#!/usr/bin/env bash
# Assemble the Lambda deployment package (no Docker needed — pure-Python deps).
#
# Produces infra/build/lambda/ containing the runtime dependencies plus the
# `kb` package. CDK points Code.from_asset at that directory.
#
# Run from anywhere; paths are resolved relative to this script.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT="$HERE/build/lambda"

echo "Building Lambda asset into $OUT"
rm -rf "$OUT"
mkdir -p "$OUT"

# Runtime dependencies (all pure Python — no --platform / Docker required).
# Use uv if available (fast, and our venv is uv-managed / pip-less); else pip.
if command -v uv >/dev/null 2>&1; then
  uv pip install --quiet --python-platform x86_64-manylinux2014 \
    boto3 fastapi mangum pypdf "pydantic>=2.9" python-multipart \
    --target "$OUT"
else
  python3 -m pip install --quiet \
    boto3 fastapi mangum pypdf "pydantic>=2.9" python-multipart \
    -t "$OUT"
fi

# The application package + the web UI (served by GET /).
cp -r "$ROOT/src/kb" "$OUT/kb"
cp -r "$ROOT/web" "$OUT/kb/web"

# Trim caches to keep the asset small.
find "$OUT" -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
find "$OUT" -type d -name "*.dist-info" -prune -exec rm -rf {} + 2>/dev/null || true

echo "Done. Asset ready at $OUT"
