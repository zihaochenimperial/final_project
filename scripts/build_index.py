#!/usr/bin/env python
"""Build data/index/rival10_index.csv (id,class,label,orig_split) from the raw RIVAL10 tree.

Only ids, class labels and the official split are written; test attribute labels are not read.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warden.data.rival10 import Rival10  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("WARDEN_DATA_ROOT", ROOT / "data/raw/rival10"))
    ap.add_argument("--out", default=ROOT / "data/index/rival10_index.csv", type=Path)
    a = ap.parse_args()
    ds = Rival10(a.root)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = {"train": 0, "test": 0}
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "class", "label", "orig_split"])
        for split in ("train", "test"):
            for r in ds.records(split):
                w.writerow([r.id, r.cls, r.label, split]); n[split] += 1
    print(f"wrote {a.out}: {n}")
    assert n == {"train": 21098, "test": 5286}, "unexpected RIVAL10 counts"
