#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

pick_webapp_python() {
  if [[ -n "${WEBAPP_PYTHON:-}" ]]; then
    printf '%s\n' "$WEBAPP_PYTHON"
    return 0
  fi
  for cand in python python3 "$HOME/anaconda3/bin/python" "$HOME/miniconda3/bin/python"; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import flask" >/dev/null 2>&1; then
      command -v "$cand"
      return 0
    fi
  done
  echo "Error: could not find a Python environment with Flask installed. Activate it or set WEBAPP_PYTHON." >&2
  return 1
}

WEBAPP_PYTHON="$(pick_webapp_python)"
if [[ -z "${LEGAL_RAG__API__SERVICE_TOKEN:-}" ]]; then
  if [[ -f .env ]]; then
    LEGAL_RAG__API__SERVICE_TOKEN="$(grep -E '^LEGAL_RAG__API__SERVICE_TOKEN=' .env | tail -n 1 | cut -d= -f2- | tr -d '\r"'\''' || true)"
  fi
  if [[ -z "${LEGAL_RAG__API__SERVICE_TOKEN:-}" ]]; then
    LEGAL_RAG__API__SERVICE_TOKEN="$("$WEBAPP_PYTHON" -c 'import secrets; print(secrets.token_urlsafe(36))')"
  fi
  export LEGAL_RAG__API__SERVICE_TOKEN
fi
API_PID=""
trap '[[ -n "$API_PID" ]] && kill "$API_PID" 2>/dev/null || true' EXIT INT TERM

if ! curl -sf http://127.0.0.1:6333/readyz >/dev/null 2>&1; then
  echo "Starting Qdrant..."
  docker compose up -d
fi

if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "Reusing running Legal RAG backend on :8000."
else
  echo "Starting Legal RAG backend on :8000..."
  uv run python scripts/serve.py --profile local --port 8000 &
  API_PID=$!
  for _ in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      break
    fi
    if ! kill -0 "$API_PID" 2>/dev/null; then
      echo "Error: Legal RAG backend exited during startup." >&2
      exit 1
    fi
    sleep 1
  done
  if ! curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "Error: Legal RAG backend did not become ready within 120s." >&2
    exit 1
  fi
fi

echo "Starting Flask web app on http://localhost:5005 (Ctrl+C to stop)..."
APP_ENV="${APP_ENV:-local}" LEGAL_RAG_URL="${LEGAL_RAG_URL:-http://127.0.0.1:8000}" "$WEBAPP_PYTHON" webapp/app.py
