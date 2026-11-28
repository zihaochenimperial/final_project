#!/bin/bash
# PreToolUse(Skill): the fate-research plugin belongs to another project (MuSc/CorrCLIP). ADR-001.
INPUT=$(cat)
S=$(printf '%s' "$INPUT" | jq -r '.tool_input.skill // empty')
case "$S" in fate-research:*|fate-research)
  echo "Blocked: fate-research skills belong to a different project and must not be used in SurroundNP." >&2; exit 2 ;;
esac
exit 0
