#!/usr/bin/env bash
# Codespaces / dev container setup for the metro defect inspection system.
set -e

echo "==> Installing system libraries (best-effort, for headless OpenCV)"
if command -v apt-get >/dev/null 2>&1 && [ "$(id -u)" = "0" ]; then
  apt-get update -qq >/dev/null 2>&1 \
    && apt-get install -y -qq libglib2.0-0 2>/dev/null || true
fi

echo "==> Installing Python dependencies"
pip install --no-cache-dir -r requirements.txt
pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<2.6"

echo "==> Preparing runtime directories"
mkdir -p webapp/uploads

if [ -n "${WEIGHTS_URL:-}" ]; then
  echo "==> Fetching weights from \$WEIGHTS_URL"
  curl -L -o /tmp/weights-bundle.zip "$WEIGHTS_URL"
  ( command -v unzip >/dev/null && unzip -o /tmp/weights-bundle.zip -d . ) \
    || python -c "import zipfile; zipfile.ZipFile('/tmp/weights-bundle.zip').extractall('.')"
  rm -f /tmp/weights-bundle.zip
  echo "==> Weights installed. Detection will be available after the server starts."
else
  echo "==> WEIGHTS_URL not set; skipping weight download."
  echo "    The server will still boot and serve the UI; detection endpoints"
  echo "    return a 'weights missing' message until weights are supplied."
  echo "    To enable detection: set a Codespace secret WEIGHTS_URL (a zip of"
  echo "    weights-TDDNet/ and weights-TLCNet/), or upload the weight dirs"
  echo "    into the codespace and restart (see README)."
fi

echo "==> Setup complete. The web server is started automatically by postStartCommand."
