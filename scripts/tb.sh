#!/bin/bash
# Start TensorBoard on tb/ (idempotent) and open it in the Windows browser (WSL2) or print the URL.
#   bash scripts/tb.sh [port]
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=${1:-6006}; mkdir -p tb
if ! curl -s -o /dev/null "http://localhost:$PORT"; then
  nohup .venv/bin/tensorboard --logdir tb --port "$PORT" --bind_all --reload_interval 15 > tb/tensorboard.log 2>&1 &
  for _ in $(seq 30); do curl -s -o /dev/null "http://localhost:$PORT" && break; sleep 1; done
fi
URL="http://localhost:$PORT"
if command -v explorer.exe >/dev/null; then explorer.exe "$URL" || true
elif command -v xdg-open >/dev/null; then xdg-open "$URL" >/dev/null 2>&1 || true; fi
echo "TensorBoard: $URL"
