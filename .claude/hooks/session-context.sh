#!/bin/bash
# SessionStart(startup|resume|compact): re-inject ANCHOR hard constraints, current phase/gate, recent commits.
DIR="${CLAUDE_PROJECT_DIR:-$(pwd)}"
echo "=== SurroundNP session context (from repo files; repo is the source of truth) ==="
echo "--- ANCHOR §0 hard constraints ---"
sed -n '/HARD-CONSTRAINTS:BEGIN/,/HARD-CONSTRAINTS:END/p' "$DIR/ANCHOR.md" | grep -v 'HARD-CONSTRAINTS'
echo "--- PLAN: current phase / next gate ---"
grep -E '^\*\*(当前阶段|下一道门槛)' "$DIR/PLAN.md"
echo "--- frozen tags ---"
for t in prereg-v1 eval-v1.0; do git -C "$DIR" tag -l "$t" | grep -q . && echo "$t: FROZEN" || echo "$t: not yet"; done
echo "--- git log --oneline -5 ---"
git -C "$DIR" log --oneline -5 2>/dev/null
echo "Rules: every task needs a handoff/TASK card tied to an A1–A7 constraint; never touch the test split."
exit 0
