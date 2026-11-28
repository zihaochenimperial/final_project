#!/bin/bash
# Make frozen files read-only (backstop for Bash edits the hook cannot see). Run after cutting tags.
set -euo pipefail
cd "$(dirname "$0")/.."
chmod a-w ANCHOR.md logs/TEST_ACCESS.log 2>/dev/null || true
ls data/MANIFEST_* >/dev/null 2>&1 && chmod a-w data/MANIFEST_*
if git tag -l prereg-v1 | grep -q .; then chmod a-w PREREG.md; chmod -R a-w splits; fi
if git tag -l eval-v1.0 | grep -q .; then chmod -R a-w src/warden/eval conf/eval tests/golden; fi
[ -n "${WARDEN_DATA_ROOT:-}" ] && chmod -R a-w "$WARDEN_DATA_ROOT"
echo "frozen paths set read-only"
