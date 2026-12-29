#!/usr/bin/env bash
cd "$(dirname "$0")/.."
export HOST=127.0.0.1
export PORT=8080
exec python webapp/app.py --host 127.0.0.1 --port 8080
