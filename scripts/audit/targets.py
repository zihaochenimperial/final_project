#!/usr/bin/env python
"""TASK-101: where does arm B's boundary target actually lie? (PLAN_v3 R1)

Takes the target from the real code path (RivalParts['contour'] -> HEDContour._targets, unchanged), on val
images without augmentation, and measures it against the signed distance phi (pixels, <0 inside):
  * share of positive target pixels at phi < 0 / phi == 0 / phi > 0 (phi is never 0 by construction)
  * where the class-balanced BCE puts its NEGATIVE weight: interior M, guard G (0<phi<=16), annulus O
    (16<phi<=32, the SL annulus of eval-v1), far F
  * the same at feature-cell resolution (area occupancy, stride 16)
Writes results/audit/D0_targets.csv, results/audit/D0_targets_summary.json and three overlay figures.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, denorm, load_ckpt, val_dataset  # noqa: E402

from warden.data.regions import area_downsample, signed_distance  # noqa: E402
from warden.eval.metrics import upsample_bilinear  # noqa: E402
from warden.losses.boundary import HEDContour  # noqa: E402

G_PX, R_PX = 16, 16          # conf/eval/protocol_v1.yaml annulus


def main():
    _, cfg = load_ckpt("b", 0)
    assert cfg["arm"]["boundary"]["target"] == "part_contour", cfg["arm"]
    ds = val_dataset(cfg)
    parts = list(cfg["data"]["parts"])
    hed = HEDContour(target=cfg["arm"]["boundary"]["target"])
    rng = np.random.default_rng(0)
    rows, per_part_ids = [], {p: [] for p in parts}
    for k in range(len(ds)):
        it = ds[k]
        batch = {kk: (v[None] if torch.is_tensor(v) else [v]) for kk, v in it.items()}
        tgt, valid = hed._targets(batch)                       # the exact training target
        for pi, p in enumerate(parts):
            if not bool(valid[0, pi]):
                continue
            m = it["mask224"][pi].numpy()
            t = tgt[0, pi].numpy().astype(bool)
            phi = signed_distance(m)
            n = t.size
            pos = t.sum()
            beta = (n - pos) / n                                  # hed_bce weights: pos beta, neg (1-beta)
            neg = ~t
            regions = {"M": phi < 0, "G": (phi > 0) & (phi <= G_PX), "O": (phi > G_PX) & (phi <= G_PX + R_PX),
                       "F": phi > G_PX + R_PX}
            r = {"idx": k, "part": p, "area_px": int(m.sum()), "pos_px": int(pos),
                 "pos_phi_lt0": float((t & (phi < 0)).sum() / pos), "pos_phi_eq0": float((t & (phi == 0)).sum() / pos),
                 "pos_phi_gt0": float((t & (phi > 0)).sum() / pos),
                 "pos_phi_values": sorted({float(v) for v in np.unique(phi[t])}),
                 "beta_pos_weight": float(beta), "neg_weight": float(1 - beta)}
            for name, reg in regions.items():
                r[f"neg_px_{name}"] = int((neg & reg).sum())
            # share of the total NEGATIVE loss weight that sits inside the part itself
            r["neg_weight_share_M"] = float((neg & regions["M"]).sum() / neg.sum())
            occ = area_downsample(t.astype(float), 16)
            frac = area_downsample(m.astype(float), 16)
            r["cells_with_target"] = int((occ > 0).sum())
            r["target_mass_in_cells_frac_ge_0.5"] = float(occ[frac >= 0.5].sum() / max(occ.sum(), 1e-9))
            r["target_mass_in_cells_frac_lt_0.5"] = float(occ[frac < 0.5].sum() / max(occ.sum(), 1e-9))
            rows.append(r)
            per_part_ids[p].append(k)
    out = ROOT / "results/audit"; out.mkdir(parents=True, exist_ok=True)
    import csv
    keys = [k for k in rows[0] if k != "pos_phi_values"]
    with open(out / "D0_targets.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow({k: r[k] for k in keys}) for r in rows]
    agg = lambda key, rs: float(np.mean([r[key] for r in rs]))  # noqa: E731
    phi_vals = sorted({v for r in rows for v in r["pos_phi_values"]})
    summary = {"n_part_instances": len(rows), "phi_values_of_positive_pixels": phi_vals,
               "overall": {k: agg(k, rows) for k in ("pos_phi_lt0", "pos_phi_eq0", "pos_phi_gt0", "neg_weight_share_M",
                                                     "beta_pos_weight", "target_mass_in_cells_frac_ge_0.5")},
               "per_part": {p: {k: agg(k, [r for r in rows if r["part"] == p])
                                for k in ("pos_phi_lt0", "pos_phi_gt0", "neg_weight_share_M", "area_px", "pos_px",
                                          "target_mass_in_cells_frac_ge_0.5")} | {"n": len(per_part_ids[p])}
                            for p in parts if per_part_ids[p]}}
    (out / "D0_targets_summary.json").write_text(json.dumps(summary, indent=1))

    # ---- figures: 30 stratified examples (up to 4 per part), three coordinate systems
    pick = []
    for p in parts:
        ids = per_part_ids[p]
        pick += [(p, i) for i in rng.choice(ids, size=min(len(ids), 4 if p != parts[-1] else 2), replace=False)]
    pick = pick[:30]
    figdir = ROOT / "docs/audit/figs_local"; figdir.mkdir(parents=True, exist_ok=True)
    for mode in ("image", "cells", "upsampled"):
        fig, axes = plt.subplots(5, 6, figsize=(18, 15))
        for ax, (p, k) in zip(axes.flat, pick):
            it = ds[int(k)]; pi = parts.index(p)
            m = it["mask224"][pi].numpy(); phi = signed_distance(m)
            t = it["contour"][pi].numpy()
            if mode == "image":
                base = denorm(it["image"]).copy()
                over = np.zeros((*m.shape, 4))
                over[(phi > 0) & (phi <= G_PX)] = (1, 1, 0, .25)               # guard: yellow
                over[(phi > G_PX) & (phi <= G_PX + R_PX)] = (1, 0, 0, .30)     # SL annulus: red
                over[(phi < 0) & ~t] = (0, .4, 1, .25)                          # interior: blue
                over[t & (phi < 0)] = (0, 1, 0, 1)                              # target inside: green
                over[t & (phi > 0)] = (1, 0, 1, 1)                              # target outside: magenta
                ax.imshow(base); ax.imshow(over)
            elif mode == "cells":
                occ = area_downsample(t.astype(float), 16); frac = area_downsample(m.astype(float), 16)
                ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
                ax.contour(occ, levels=[1e-6], colors="m", linewidths=1)
                ax.imshow(np.ma.masked_equal(occ, 0), cmap="autumn", alpha=.7)
            else:
                occ = area_downsample(t.astype(float), 16)
                up = upsample_bilinear(occ, m.shape)                          # what a 14x14 map can express
                ax.imshow(up, cmap="magma"); ax.contour(m, levels=[.5], colors="c", linewidths=.8)
            ax.set_title(f"{p} #{k}", fontsize=8); ax.axis("off")
        fig.suptitle({"image": "B target on the image (green = inside part, magenta = outside; blue interior, yellow guard 0-16px, red SL annulus 16-32px)",
                      "cells": "B target at feature-cell resolution (blue = part occupancy, colour = target occupancy)",
                      "upsampled": "cell-occupancy of the target, bilinearly upsampled to 224 (cyan = part boundary)"}[mode])
        fig.tight_layout(); fig.savefig(figdir / f"targets_{mode}.png", dpi=70); plt.close(fig)
    print(json.dumps(summary["overall"], indent=1), summary["phi_values_of_positive_pixels"])


if __name__ == "__main__":
    main()
