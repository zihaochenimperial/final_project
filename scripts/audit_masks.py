#!/usr/bin/env python
"""Phase 0 mask audit -> docs/data_audit.md table + results/audit/*.csv.

Input: a part index CSV with columns id,class,split,part,present,mask_path
(mask_path empty when the part is absent). Produced by the dataset adapter (TASK-001).
"""
import argparse
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warden.conformal import min_calibration_size  # noqa: E402
from warden.data.quality import mask_quality  # noqa: E402
from warden.data.regions import part_scale  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", default=ROOT / "results/audit", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(lambda: defaultdict(list))
    absent_calib = defaultdict(int)
    absent_calib_by_class = defaultdict(int)
    with open(a.index) as f:
        for row in csv.DictReader(f):
            p = row["part"]
            if row["present"] == "1" and row["mask_path"]:
                m = np.array(Image.open(row["mask_path"]).convert("L")) > 127
                if m.any():
                    q = mask_quality(m)
                    stats[p]["s"].append(part_scale(m, a.stride))
                    for k in ("kappa", "vertex_density", "q", "n_components"):
                        stats[p][k].append(q[k])
            elif row["split"] == "calib":
                absent_calib[p] += 1
                absent_calib_by_class[(p, row["class"])] += 1
    n_min = min_calibration_size(a.alpha)
    lines = ["| part | n_present | median s_p | kappa | vertex dens. | median q | multi-comp % | calib absent | G0 ok |",
             "|---|---|---|---|---|---|---|---|---|"]
    ok_parts = 0
    for p in sorted(stats):
        st = stats[p]
        ms = statistics.median(st["s"])
        ok = ms >= 1 and absent_calib[p] >= n_min
        ok_parts += ok
        lines.append(f"| {p} | {len(st['s'])} | {ms:.2f} | {statistics.median(st['kappa']):.2f} | "
                     f"{statistics.median(st['vertex_density']):.3f} | {statistics.median(st['q']):.3f} | "
                     f"{100*np.mean(np.array(st['n_components'])>1):.1f} | {absent_calib[p]} | {'✅' if ok else '❌'} |")
    (a.out / "part_summary.md").write_text("\n".join(lines) + "\n")
    with open(a.out / "absent_by_part_class.csv", "w") as f:
        f.write("part,class,calib_absent\n")
        for (p, c), n in sorted(absent_calib_by_class.items()):
            f.write(f"{p},{c},{n}\n")
    print("\n".join(lines))
    print(f"\nG0: {ok_parts} parts pass (need >= 6, target 8)  -> {'PASS' if ok_parts >= 6 else 'FAIL'}")
