#!/usr/bin/env python
"""Phase 0 mask audit (TASK-003). Reads train/val/calib only -- never the test split.

Outputs
  results/audit/part_instances.csv(.gz) one row per (image, local part): split, present, has_mask, geometry, quality
  results/audit/prevalence.csv       part x class prevalence on train (defines "same-class" groups)
  results/audit/absent_counts.csv    calib/val absent counts, overall and same-class, per part (and per part x class)
  results/audit/part_summary.md      table pasted into docs/data_audit.md, with the G0 verdict
  cache/audit_visual/<part>.jpg      50-image overlay sheets for the human visual check (gitignored: licensed data)
"""
import argparse
import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warden.conformal import min_calibration_size  # noqa: E402
from warden.data.quality import mask_quality  # noqa: E402
from warden.data.regions import feature_regions, part_scale  # noqa: E402
from warden.data.rival10 import ALL_ATTRS, CLASSES, LOCAL_PARTS, Rival10  # noqa: E402
from warden.data.splits import TestSetGuard, load_splits  # noqa: E402

STRIDE = 16
DS = None


def _init(root):
    global DS
    DS = Rival10(root)


def _audit_one(args):
    rec, split = args
    labels = DS.attr_labels(rec)
    masks = DS.part_masks(rec)
    rows = []
    for p in LOCAL_PARTS:
        present = int(labels[ALL_ATTRS.index(p)])
        m = masks.get(p)
        row = {"id": rec.id, "class": rec.cls, "split": split, "part": p, "present": present,
               "has_mask": int(m is not None and m.any())}
        if row["has_mask"]:
            q = mask_quality(m)
            fr = feature_regions(m, STRIDE) if not m.all() else {"eta": float("nan")}
            row.update(area=q["area"], s=part_scale(m, STRIDE), kappa=q["kappa"],
                       vertex_density=q["vertex_density"], q=q["q"], n_components=q["n_components"],
                       eta=fr["eta"])
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("WARDEN_DATA_ROOT", ROOT / "data/raw/rival10"))
    ap.add_argument("--splits", default=ROOT / "splits/rival10_v1.json")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--same_class_min_prevalence", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=ROOT / "results/audit", type=Path)
    ap.add_argument("--visual", default=ROOT / "cache/audit_visual", type=Path)
    ap.add_argument("--visual_n", type=int, default=50)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    splits = load_splits(str(a.splits))
    guard = TestSetGuard(splits)
    split_of = {i: s for s in ("train", "val", "calib") for i in splits[s]}
    guard.check(split_of)                       # raises if any test id slipped in
    ds = Rival10(a.root)
    jobs = [(r, split_of[r.id]) for r in ds.records("train")]

    with Pool(a.workers, initializer=_init, initargs=(str(a.root),)) as pool:
        rows = [row for rs in pool.imap_unordered(_audit_one, jobs, chunksize=64) for row in rs]
    rows.sort(key=lambda r: (r["part"], r["id"]))
    cols = ["id", "class", "split", "part", "present", "has_mask", "area", "s", "kappa",
            "vertex_density", "q", "n_components", "eta"]
    with open(a.out / "part_instances.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)

    # prevalence on train only (defines same-class groups without looking at calib)
    cnt = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["split"] == "train":
            c = cnt[(r["part"], r["class"])]; c[0] += r["present"]; c[1] += 1
    prev = {k: v[0] / v[1] for k, v in cnt.items()}
    with open(a.out / "prevalence.csv", "w") as f:
        f.write("part," + ",".join(CLASSES) + "\n")
        for p in LOCAL_PARTS:
            f.write(p + "," + ",".join(f"{prev.get((p, c), 0):.3f}" for c in CLASSES) + "\n")
    rel = {p: [c for c in CLASSES if prev.get((p, c), 0) >= a.same_class_min_prevalence] for p in LOCAL_PARTS}

    n_min = min_calibration_size(a.alpha)
    absent = defaultdict(int)
    for r in rows:
        if r["present"] == 0 and r["split"] in ("calib", "val"):
            absent[(r["part"], r["split"], "any", "")] += 1
            if r["class"] in rel[r["part"]]:
                absent[(r["part"], r["split"], "same", "")] += 1
                absent[(r["part"], r["split"], "same", r["class"])] += 1
    with open(a.out / "absent_counts.csv", "w") as f:
        f.write("part,split,kind,class,n_absent\n")
        for k in sorted(absent):
            f.write(",".join(map(str, k)) + f",{absent[k]}\n")

    by = defaultdict(list)
    lab_mask = defaultdict(lambda: [0, 0])           # [present w/o mask, mask w/o present]
    for r in rows:
        if r["has_mask"] and r["split"] == "train":
            by[r["part"]].append(r)
        lm = lab_mask[r["part"]]
        lm[0] += r["present"] == 1 and not r["has_mask"]
        lm[1] += r["present"] == 0 and r["has_mask"]

    def med(xs):
        xs = [x for x in xs if x == x]
        return statistics.median(xs) if xs else float("nan")

    hdr = ("| part | same-class groups (train prev. ≥ {:.0%}) | n_present (train) | median s_p @16 | median η | "
           "median κ | vertex dens. | median q | multi-comp % | calib absent (same-class) | label/mask mismatch | G0 |")
    lines = [hdr.format(a.same_class_min_prevalence), "|" + "---|" * 12]
    verdict = {}
    for p in LOCAL_PARTS:
        st = by[p]
        ms = med([r["s"] for r in st])
        n_abs = absent.get((p, "calib", "same", ""), 0)
        ok = bool(st) and ms >= 1 and n_abs >= n_min
        verdict[p] = {"median_s": ms, "calib_absent_same_class": n_abs, "n_present_train": len(st),
                      "median_q": med([r["q"] for r in st]), "pass": ok, "groups": rel[p]}
        lines.append(
            f"| {p} | {', '.join(rel[p])} | {len(st)} | {ms:.2f} | {med([r['eta'] for r in st]):.2f} | "
            f"{med([r['kappa'] for r in st]):.2f} | {med([r['vertex_density'] for r in st]):.3f} | "
            f"{verdict[p]['median_q']:.3f} | {100 * np.mean([r['n_components'] > 1 for r in st]) if st else 0:.1f} | "
            f"{n_abs} | {lab_mask[p][0]}/{lab_mask[p][1]} | {'✅' if ok else '❌'} |")
    n_ok = sum(v["pass"] for v in verdict.values())
    lines.append("")
    lines.append(f"G0 (alpha={a.alpha}, need n ≥ {n_min} same-class absent in calib and median s_p ≥ 1): "
                 f"**{n_ok} parts pass** (need ≥ 6, target 8) → **{'PASS' if n_ok >= 6 else 'FAIL'}**")
    (a.out / "part_summary.md").write_text("\n".join(lines) + "\n")
    (a.out / "g0_verdict.json").write_text(json.dumps({"alpha": a.alpha, "n_min": n_min, "n_pass": n_ok,
                                                       "parts": verdict}, indent=1))
    print("\n".join(lines))

    if a.visual_n:
        make_visual_sheets(ds, rows, a.visual, a.visual_n)


def make_visual_sheets(ds, rows, out, n, seed=0):
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    recs = {r.id: r for r in ds.records("train")}
    for p in LOCAL_PARTS:
        cand = [r["id"] for r in rows if r["part"] == p and r["has_mask"] and r["split"] == "train"]
        pick = rng.choice(cand, size=min(n, len(cand)), replace=False) if cand else []
        tiles = []
        for iid in pick:
            rec = recs[iid]
            img = np.asarray(ds.image(rec).resize((112, 112)), dtype=np.float32)
            m = np.asarray(Image.fromarray(ds.part_masks(rec, [p])[p].astype(np.uint8) * 255).resize((112, 112))) > 127
            img[m] = 0.45 * img[m] + 0.55 * np.array([255, 0, 0])
            tiles.append(img.astype(np.uint8))
        if not tiles:
            continue
        cols = 10
        rows_n = int(np.ceil(len(tiles) / cols))
        sheet = np.full((rows_n * 112, cols * 112, 3), 255, np.uint8)
        for k, t in enumerate(tiles):
            r_, c_ = divmod(k, cols)
            sheet[r_ * 112:(r_ + 1) * 112, c_ * 112:(c_ + 1) * 112] = t
        Image.fromarray(sheet).save(out / f"{p}.jpg", quality=85)
        (out / f"{p}_ids.txt").write_text("\n".join(pick) + "\n")


if __name__ == "__main__":
    main()
