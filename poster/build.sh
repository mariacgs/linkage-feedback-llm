#!/usr/bin/env bash
# Build poster/Group91.pdf (A2) from poster/poster.html with headless Chrome or Chromium.
set -euo pipefail
cd "$(dirname "$0")"
CHROME=$(command -v google-chrome || command -v chromium || command -v chromium-browser)
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf-no-header \
  --print-to-pdf="$PWD/Group91.pdf" "file://$PWD/poster.html" 2>/dev/null
pdfinfo Group91.pdf | grep -E "Pages|Page size"
