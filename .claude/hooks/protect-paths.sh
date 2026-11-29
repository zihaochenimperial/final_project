#!/bin/bash
# PreToolUse(Edit|Write|NotebookEdit): block edits to frozen paths (ADR-004).
#   always:          ANCHOR.md (unless .unlock/ANCHOR), data/MANIFEST*, logs/TEST_ACCESS.log
#   after prereg-v1: PREREG.md, splits/
#   after eval-v1.0: src/warden/eval/, conf/eval/, tests/golden/ (unless .unlock/EVAL)
# Exit 2 = block and feed the reason back to Claude.
INPUT=$(cat)
DIR="${CLAUDE_PROJECT_DIR:-$(pwd)}"
P=$(printf '%s' "$INPUT" | jq -r '.tool_input.file_path // .tool_input.notebook_path // empty')
[ -z "$P" ] && exit 0
P="${P//\\//}"
# make path relative to the project
case "$P" in "$DIR"/*) REL="${P#"$DIR"/}" ;; /*) REL="$P" ;; *) REL="$P" ;; esac
block() { echo "Blocked: $REL is frozen ($1). Do not work around this; write a handoff/ note and ask the human." >&2; exit 2; }
# frozen if the git tag exists OR FROZEN.json (committed marker, ADR-014) names it
has_tag() {
  git -C "$DIR" tag -l "$1" 2>/dev/null | grep -q . && return 0
  [ -f "$DIR/FROZEN.json" ] && jq -e --arg t "$1" '.[$t] // empty' "$DIR/FROZEN.json" >/dev/null 2>&1
}

case "$REL" in
  ANCHOR.md) [ -f "$DIR/.unlock/ANCHOR" ] || block "ANCHOR is append-only and human-owned; human must create .unlock/ANCHOR" ;;
  data/MANIFEST*|logs/TEST_ACCESS.log|FROZEN.json) block "hash manifest / test-access log / freeze markers are never edited by agents" ;;
esac
if has_tag prereg-v1; then
  case "$REL" in PREREG.md|splits/*) block "frozen at tag prereg-v1; changes need a new ADR and a human" ;; esac
fi
if has_tag eval-v1.0 && [ ! -f "$DIR/.unlock/EVAL" ]; then
  case "$REL" in src/warden/eval/*|conf/eval/*|tests/golden/*) block "eval is frozen at eval-v1.x; human must create .unlock/EVAL first" ;; esac
fi
exit 0
