#!/usr/bin/env bash

# Start the ThaparVerse backend and frontend together for local development.
# Usage from the project root: ./dev.sh

set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/thaparverse-backend"
FRONTEND_DIR="$ROOT_DIR/thaparverse-frontend"

cleanup() {
  trap - INT TERM EXIT
  if [[ -n "${BACKEND_PID:-}" ]]; then kill "$BACKEND_PID" 2>/dev/null || true; fi
  if [[ -n "${FRONTEND_PID:-}" ]]; then kill "$FRONTEND_PID" 2>/dev/null || true; fi
}
trap cleanup INT TERM EXIT

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required. Install Python 3.11 or 3.12 and try again."
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "npm is required. Install Node.js and try again."
  exit 1
fi

BACKEND_PYTHON="python3"
if [[ -x "$BACKEND_DIR/.venv312/bin/python" ]]; then
  BACKEND_PYTHON="$BACKEND_DIR/.venv312/bin/python"
elif [[ -x "$BACKEND_DIR/.venv/bin/python" ]]; then
  BACKEND_PYTHON="$BACKEND_DIR/.venv/bin/python"
elif [[ -x "$BACKEND_DIR/venv/bin/python" ]]; then
  BACKEND_PYTHON="$BACKEND_DIR/venv/bin/python"
fi

echo "Starting backend at http://localhost:8000"
(
  cd "$BACKEND_DIR"
  exec "$BACKEND_PYTHON" -m uvicorn main:app --reload --port 8000
) &
BACKEND_PID=$!

echo "Starting frontend at http://localhost:5173"
(
  cd "$FRONTEND_DIR"
  exec npm run dev -- --host 127.0.0.1
) &
FRONTEND_PID=$!

echo "ThaparVerse is running. Press Ctrl+C to stop both services."
wait "$BACKEND_PID" "$FRONTEND_PID"
