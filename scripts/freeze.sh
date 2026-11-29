#!/bin/bash
# Make frozen files read-only (backstop for Bash edits the hook cannot see). Run after cutting tags.
set -euo pipefail
cd "$(dirname "$0")/.."
chmod a-w ANCHOR.md logs/TEST_ACCESS.log 2>/dev/null || true
ls data/MANIFEST_* >/dev/null 2>&1 && chmod a-w data/MANIFEST_*
frozen() { git tag -l "$1" | grep -q . || { [ -f FROZEN.json ] && jq -e --arg t "$1" '.[$t] // empty' FROZEN.json >/dev/null; }; }
chmod a-w FROZEN.json 2>/dev/null || true
if frozen prereg-v1; then chmod a-w PREREG.md; chmod -R a-w splits; fi
if frozen eval-v1.0; then chmod -R a-w src/warden/eval conf/eval tests/golden; fi
[ -n "${WARDEN_DATA_ROOT:-}" ] && chmod -R a-w "$WARDEN_DATA_ROOT"
echo "frozen paths set read-only"
