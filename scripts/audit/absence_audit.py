#!/usr/bin/env python
"""TASK-106: same-class absence — full within-class ROC/PR and a blind label-audit sheet (PLAN_v3 R7). Val only.

ROC/PR per run x part: positives = present pairs, negatives = same-class absent pairs (the eval-v1 FPR@95 population);
threshold for TPR 95 % taken on val positives as in eval-v1; also FPR at TPR 80 / 90 %, AUROC, AP, counts.
Blind sheet: 50 "high-score" + 50 "random" same-class absent (image, part) pairs, stratified by part; the score used
for "high" is the mean over the six pilot runs of each run's z-scored presence logit. The sheet shows the image and
the part name only, in shuffled order; which group an item came from is kept in a local key file.
Images stay on this machine (results/audit/local/, git-ignored: RIVAL10 licence forbids redistribution).
Outputs: results/audit/absence_roc.csv, results/audit/absence_roc_curves.csv, results/audit/absence_blind_sheet.csv
(item, image id, part, empty label columns), results/audit/local/absence_blind/{index.html, *.jpg, key.json}.
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, RUN_IDS, data_root, load_ckpt, loader, to_dev, val_dataset  # noqa: E402

from warden.eval import metrics as M  # noqa: E402

LOCAL = ROOT / "results/audit/local/absence_blind"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def scores(ds):
    P = {}
    for key in RUN_IDS:
        model, _ = load_ckpt(*key, DEV)
        P[key] = np.concatenate([model(to_dev(b, DEV)["image"])["presence"].float().cpu().numpy() for b in loader(ds, 64)])
    return P


def roc(pos, neg):
    t = np.unique(np.r_[pos, neg])[::-1]
    tpr = np.array([(pos >= x).mean() for x in t]); fpr = np.array([(neg >= x).mean() for x in t])
    return t, tpr, fpr


def main():
    _, cfg = load_ckpt("a", 0)
    ds = val_dataset(cfg)
    parts = list(cfg["data"]["parts"])
    present = np.stack([ds[k]["present"].numpy() for k in range(len(ds))]) > 0
    same = np.stack([ds[k]["same_class"].numpy() for k in range(len(ds))]) > 0
    P = scores(ds)
    summ, curves = [], []
    for key, s in P.items():
        for i, p in enumerate(parts):
            pos, neg = s[present[:, i], i], s[(~present[:, i]) & same[:, i], i]
            if not len(pos) or not len(neg):
                continue
            t95 = M.threshold_at_tpr(pos, 0.95)
            row = {"run": f"{key[0]}{key[1]}", "part": p, "n_pos": len(pos), "n_neg_same_class": len(neg),
                   "AUROC": M.auroc(np.r_[pos, neg], np.r_[np.ones(len(pos)), np.zeros(len(neg))]),
                   "AP_within_class": M.average_precision(np.r_[pos, neg], np.r_[np.ones(len(pos)), np.zeros(len(neg))]),
                   "thr_tpr95": t95, "actual_tpr_at_thr": float((pos >= t95).mean()), "FPR95": float((neg >= t95).mean())}
            for q in (0.8, 0.9):
                tq = M.threshold_at_tpr(pos, q); row[f"FPR{int(q * 100)}"] = float((neg >= tq).mean())
            summ.append(row)
            t, tpr, fpr = roc(pos, neg)
            sel = np.unique(np.linspace(0, len(t) - 1, 101).astype(int))
            curves += [{"run": row["run"], "part": p, "thr": float(t[j]), "tpr": float(tpr[j]), "fpr": float(fpr[j])} for j in sel]
    with open(ROOT / "results/audit/absence_roc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(summ[0])); w.writeheader(); w.writerows(summ)
    with open(ROOT / "results/audit/absence_roc_curves.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(curves[0])); w.writeheader(); w.writerows(curves)

    # ---- blind sheet
    z = np.mean([(s - s.mean(0)) / (s.std(0) + 1e-9) for s in P.values()], axis=0)
    cand = [(k, i) for k in range(len(ds)) for i in range(len(parts)) if (not present[k, i]) and same[k, i]]
    rng = np.random.default_rng(2026)
    by_part = {i: [c for c in cand if c[1] == i] for i in range(len(parts))}
    per = {i: 50 * len(by_part[i]) // len(cand) for i in by_part}
    while sum(per.values()) < 50:                      # largest remainders
        i = max(by_part, key=lambda j: 50 * len(by_part[j]) / len(cand) - per[j]); per[i] += 1
    high, rand = [], []
    for i, cs in by_part.items():
        cs_sorted = sorted(cs, key=lambda c: -z[c])
        top = cs_sorted[: max(per[i] * 3, per[i])]     # top tail of this part, then sample from it
        high += [top[j] for j in rng.choice(len(top), size=min(per[i], len(top)), replace=False)]
        rest = [c for c in cs if c not in high]
        rand += [rest[j] for j in rng.choice(len(rest), size=min(per[i], len(rest)), replace=False)]
    items = [("high", c) for c in high] + [("random", c) for c in rand]
    order = rng.permutation(len(items))
    LOCAL.mkdir(parents=True, exist_ok=True)
    key, sheet, html = [], [], ["<html><head><meta charset='utf-8'><title>Absence audit</title><style>"
                                 "body{font-family:sans-serif} .it{display:inline-block;margin:8px;width:300px;vertical-align:top}"
                                 "img{width:300px}</style></head><body><h2>Blind audit: is the named part visible?</h2>"
                                 "<p>For each item fill <b>results/audit/absence_blind_sheet.csv</b> column <code>label</code> with one of: "
                                 "<b>visible</b> (part clearly in the image → missed annotation), <b>occluded</b> (part belongs to the object "
                                 "but is hidden), <b>absent</b> (genuinely not there), <b>unclear</b>. Optional note in <code>note</code>.</p>"]
    for n, j in enumerate(order, 1):
        grp, (k, i) = items[j]
        rec = ds.recs[k]
        img = ds.ds.image(rec).convert("RGB")
        img.save(LOCAL / f"{n:03d}.jpg", quality=90)
        sheet.append({"item": n, "image_id": rec.id, "class": rec.cls, "part": parts[i], "label": "", "note": ""})
        key.append({"item": n, "group": grp, "image_id": rec.id, "part": parts[i], "mean_z_score": float(z[k, i])})
        html.append(f"<div class='it'><img src='{n:03d}.jpg'><br><b>#{n}</b> class: {rec.cls} — part: <b>{parts[i]}</b></div>")
    (LOCAL / "index.html").write_text("\n".join(html + ["</body></html>"]))
    (LOCAL / "key.json").write_text(json.dumps(key, indent=1))
    with open(ROOT / "results/audit/absence_blind_sheet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(sheet[0])); w.writeheader(); w.writerows(sheet)
    print(f"sheet: {len(sheet)} items; per-part quota {dict((parts[i], v) for i, v in per.items())}")
    agg = {}
    for r in summ:
        agg.setdefault(r["run"], []).append(r)
    for run, rs in agg.items():
        print(run, {k: round(float(np.mean([r[k] for r in rs])), 3) for k in ("AUROC", "FPR80", "FPR90", "FPR95", "actual_tpr_at_thr")},
              "n_neg range", min(r["n_neg_same_class"] for r in rs), max(r["n_neg_same_class"] for r in rs))


if __name__ == "__main__":
    main()
