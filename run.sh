#!/usr/bin/env bash
# Launch the Fluency-First Spanish app (Stage 1 slice).
set -e
cd "$(dirname "$0")"
exec .venv/bin/python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000 "$@"
