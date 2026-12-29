#!/usr/bin/env bash
set -e

echo "==> Installing Python dependencies (CPU PyTorch)"
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt
mkdir -p webapp/uploads

if [ -n "${WEIGHTS_URL:-}" ]; then
  echo "==> WEIGHTS_URL set: downloading custom weights bundle"
  curl -fL -o /tmp/custom-weights.zip "$WEIGHTS_URL"
  echo "    Uploaded archive saved at /tmp/custom-weights.zip; start the app and install via UI if needed."
else
  echo "==> Downloading open CV inference weights (~48 MB)"
  python scripts/download_cv_weights.py || echo "    Weight download failed; use the UI upload button later."
fi
