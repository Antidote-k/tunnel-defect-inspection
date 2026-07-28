#!/usr/bin/env bash
# Start the Metro Tunnel Defect Inspection web server.
# Used by the Codespaces devcontainer postStartCommand so the app is live
# the moment the codespace finishes building (no manual command needed).
set -e
cd "$(dirname "$0")/.."
export PORT="${PORT:-8080}"
echo "==> Metro Tunnel Defect Inspection starting on http://0.0.0.0:${PORT}"
exec python webapp/app.py
