#!/usr/bin/env python
"""Build / check hash manifests.

  python scripts/manifest.py eval [--check]            -> src/warden/eval/EVAL_MANIFEST.json
  python scripts/manifest.py data --root DIR [--check] -> data/MANIFEST_rival10_v1.sha256
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, sha256_file  # noqa: E402

EVAL_FILES = ["src/warden/eval", "conf/eval", "tests/golden"]
EVAL_MANIFEST = ROOT / "src/warden/eval/EVAL_MANIFEST.json"
DATA_MANIFEST = ROOT / "data/MANIFEST_rival10_v1.sha256"


def eval_entries():
    out = {}
    for d in EVAL_FILES:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and p != EVAL_MANIFEST and "__pycache__" not in p.parts:
                out[str(p.relative_to(ROOT))] = sha256_file(p)
    return out


def cmd_eval(check: bool) -> int:
    cur = eval_entries()
    if not check:
        EVAL_MANIFEST.write_text(json.dumps(cur, indent=2, sort_keys=True) + "\n")
        print(f"wrote {EVAL_MANIFEST.relative_to(ROOT)} ({len(cur)} files)")
        return 0
    if not EVAL_MANIFEST.exists():
        print("EVAL_MANIFEST.json missing"); return 1
    ref = json.loads(EVAL_MANIFEST.read_text())
    bad = sorted(set(ref) ^ set(cur)) + sorted(k for k in ref if k in cur and ref[k] != cur[k])
    for k in bad:
        print(f"MISMATCH {k}")
    print("EVAL_MANIFEST OK" if not bad else f"EVAL_MANIFEST FAIL ({len(bad)})")
    return 1 if bad else 0


def cmd_data(root: Path, check: bool) -> int:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not check:
        with open(DATA_MANIFEST, "w") as f:
            for p in files:
                f.write(f"{sha256_file(p)}  {p.relative_to(root)}\n")
        print(f"wrote {DATA_MANIFEST.relative_to(ROOT)} ({len(files)} files)")
        return 0
    bad = 0
    ref = {}
    for line in DATA_MANIFEST.read_text().splitlines():
        h, rel = line.split("  ", 1)
        ref[rel] = h
    present = {str(p.relative_to(root)) for p in files}
    for rel, h in ref.items():
        p = root / rel
        if rel not in present or sha256_file(p) != h:
            bad += 1; print(f"MISMATCH {rel}")
    extra = present - set(ref)
    for rel in sorted(extra):
        bad += 1; print(f"EXTRA {rel}")
    print("DATA MANIFEST OK" if not bad else f"DATA MANIFEST FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["eval", "data"])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    sys.exit(cmd_eval(a.check) if a.kind == "eval" else cmd_data(a.root, a.check))
