#!/usr/bin/env python
"""Generate splits/rival10_v1.json from an index CSV (columns: id,class,orig_split).

The index CSV is produced by the RIVAL10 dataset adapter (TASK-001). Refuses to
overwrite an existing split file: the split is frozen once written.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warden.data.splits import make_splits, split_hash  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", default=ROOT / "splits/rival10_v1.json", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.out.exists():
        sys.exit(f"{a.out} exists and is frozen; bump the version (ADR) instead of overwriting")
    tr_ids, tr_y, te_ids = [], [], []
    with open(a.index) as f:
        for row in csv.DictReader(f):
            if row["orig_split"] == "train":
                tr_ids.append(row["id"]); tr_y.append(row["class"])
            elif row["orig_split"] == "test":
                te_ids.append(row["id"])
    s = make_splits(tr_ids, tr_y, te_ids, seed=a.seed)
    s["_meta"] = {"version": "rival10_v1", "seed": a.seed, "fractions": [0.8, 0.1, 0.1],
                  "counts": {k: len(v) for k, v in s.items() if not k.startswith("_")},
                  "sha256": split_hash(s)}
    a.out.write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
    print(json.dumps(s["_meta"], indent=1))
    print("Expected RIVAL10 counts: train 16,878 / val 2,110 / calib 2,110 / test 5,286 (±rounding)")
