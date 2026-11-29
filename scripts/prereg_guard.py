#!/usr/bin/env python
"""prereg-guard: a change touching protected paths must also append an ADR to DECISIONS.md.

  python scripts/prereg_guard.py --base origin/main
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALWAYS = ["ANCHOR.md", "data/MANIFEST", "logs/TEST_ACCESS.log", "FROZEN.json"]
AFTER_PREREG = ["PREREG.md", "splits/"]
AFTER_EVAL = ["src/warden/eval/", "conf/eval/", "tests/golden/"]


def sh(*a):
    return subprocess.check_output(a, cwd=ROOT, text=True).strip()


def tag_exists(t):
    """Frozen if the git tag exists or the committed FROZEN.json marker names it (ADR-014)."""
    if sh("git", "tag", "-l", t):
        return True
    f = ROOT / "FROZEN.json"
    if f.exists():
        import json
        return bool(json.loads(f.read_text()).get(t))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="origin/main")
    a = ap.parse_args()
    changed = sh("git", "diff", "--name-only", f"{a.base}...HEAD").splitlines()
    protected = list(ALWAYS)
    if tag_exists("prereg-v1"):
        protected += AFTER_PREREG
    if tag_exists("eval-v1.0"):
        protected += AFTER_EVAL
    hits = [f for f in changed if any(f == p or f.startswith(p) for p in protected)]
    # appending to TEST_ACCESS.log is legitimate only via final_eval.py and is never committed by agents
    if not hits:
        print("prereg-guard PASS (no protected paths touched)"); return 0
    diff = sh("git", "diff", f"{a.base}...HEAD", "--", "DECISIONS.md")
    added_adr = re.findall(r"^\+## (ADR-\d+)", diff, flags=re.M)
    print("protected paths touched:\n  " + "\n  ".join(hits))
    if added_adr:
        print(f"prereg-guard PASS (justified by {', '.join(added_adr)})"); return 0
    print("prereg-guard FAIL: append an ADR to DECISIONS.md explaining this change"); return 1


if __name__ == "__main__":
    sys.exit(main())
