#!/usr/bin/env python
"""Run at every training start: exits non-zero if raw data or the split file changed."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from warden.data.splits import load_splits, split_hash  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("WARDEN_DATA_ROOT", ROOT / "data/raw/rival10"))
    ap.add_argument("--splits", default=ROOT / "splits/rival10_v1.json")
    ap.add_argument("--expect-split-hash", default=None)
    a = ap.parse_args()
    rc = subprocess.call([sys.executable, str(ROOT / "scripts/manifest.py"), "data", "--root", str(a.root), "--check"])
    if rc:
        sys.exit(rc)
    s = load_splits(str(a.splits))
    h = split_hash(s)
    if a.expect_split_hash and h != a.expect_split_hash:
        print(f"split hash {h} != expected {a.expect_split_hash}"); sys.exit(1)
    print(f"split_hash={h}")
