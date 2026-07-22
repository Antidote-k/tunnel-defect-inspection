#!/usr/bin/env bash
# Codespaces / dev container setup for the metro defect inspection system.
set -e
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
else
  echo "==> WEIGHTS_URL not set; skipping weight download."
fi
echo "==> Setup complete. Start with: python webapp/app.py"
