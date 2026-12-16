#!/usr/bin/env bash
# Build poster/poster.pdf (A2) from poster/poster.html with headless Chrome or Chromium.
set -euo pipefail
cd "$(dirname "$0")"
CHROME=$(command -v google-chrome || command -v chromium || command -v chromium-browser)
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf-no-header \
  --print-to-pdf="$PWD/poster.pdf" "file://$PWD/poster.html" 2>/dev/null
pdfinfo poster.pdf | grep -E "Pages|Page size"
