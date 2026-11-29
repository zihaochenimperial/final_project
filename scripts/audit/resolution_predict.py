#!/usr/bin/env python
"""Pre-training geometric predictions for the Mechanism Gate resolution axis (chat-side request, 2026-11-29).

For each setting (stride 32 / 16 / 8 at 224 px input, and stride 16 at 448 px input) and val part masks (no model):
project the part-boundary target (|phi| <= 1 px at the native resolution) and the inward bands (d scaled with the
stride: {0,4,6,8} * s / 16 px, thickness-clipped) onto bilinearly upsampled feature maps (what the concept map can
express), and report
  * mean signed distance of the expressible mass, in native px and in 224-px units      -> predicted outward shift
  * share of the expressible mass inside the part, in the guard band and in the SL annulus (16 < phi <= 32 at 224 px,
    i.e. 32 < phi <= 64 at 448 px)                                                        -> predicted leakage driver
  * the measured sigma of the upsampling kernel (unit impulse) vs s / sqrt(6)
The stride-16 / 224 row reproduces results/audit/IBS_targets.json (+3.4 px), which matched the trained models' +2.8 to
+3.9 px edge shift (docs/audit/D1-D5.md). Writes results/audit/resolution_predictions.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, data_root  # noqa: E402

from warden.data.dataset import RivalParts, load_same_class_groups  # noqa: E402
from warden.data.regions import contour_band, inward_band, signed_distance  # noqa: E402
from warden.data.splits import load_splits  # noqa: E402
from warden.eval.metrics import upsample_bilinear  # noqa: E402

PARTS = ["long-snout", "wings", "wheels", "text", "horns", "ears", "colored-eyes", "tail", "mane"]
SETTINGS = [(32, 224), (16, 224), (8, 224), (16, 448)]


def projector(S, F):
    U = np.zeros((S * S, F * F), np.float32)
    for j in range(F * F):
        e = np.zeros(F * F); e[j] = 1
        U[:, j] = upsample_bilinear(e.reshape(F, F), (S, S)).ravel()
    return U, (np.linalg.pinv((U.T @ U).astype(np.float64)) @ U.T.astype(np.float64)).astype(np.float32)


def sigma_up(S, F):
    z = np.zeros((F, F)); z[F // 2, F // 2] = 1
    prof = upsample_bilinear(z, (S, S)).sum(0); x = np.arange(S) + .5
    mu = (prof * x).sum() / prof.sum()
    return float(np.sqrt((prof * (x - mu) ** 2).sum() / prof.sum()))


def main(n_images=400):
    splits = load_splits(str(ROOT / "splits/rival10_v1.json"))
    groups = load_same_class_groups(ROOT / "results/audit/g0_verdict.json")
    ids = list(np.random.default_rng(0).choice(splits["val"], size=n_images, replace=False))
    out = {"n_images": n_images, "settings": {}}
    for stride, S in SETTINGS:
        F = S // stride
        scale = S / 224                                     # native px per 224-px unit
        U, Up = projector(S, F)
        ds = RivalParts(data_root(), ids, splits, PARTS, groups, train=False, size=S, stride=stride)
        dgrid = [d * stride / 16 * scale for d in (0, 4, 6, 8)]   # scaled with the cell size, in native px
        acc = {"b": []} | {f"ibs_d{d:g}": [] for d in dgrid}
        for k in range(len(ds)):
            it = ds[k]
            for pi in range(len(PARTS)):
                m = it["mask224"][pi].numpy()
                if not (it["present"][pi] > 0 and m.any() and not m.all()):
                    continue
                phi = signed_distance(m)
                g0, g1 = 16 * scale, 32 * scale
                targets = {"b": contour_band(m, 2.0, phi)}
                targets |= {f"ibs_d{d:g}": inward_band(m, d, 2.0, phi, clip=True) for d in dgrid}
                for name, t in targets.items():
                    pr = np.clip(U @ (Up @ t.ravel().astype(np.float32)), 0, None)
                    tot = pr.sum()
                    if tot <= 0:
                        continue
                    f = phi.ravel()
                    acc[name].append({"mean_phi_native": float((pr * f).sum() / tot),
                                      "inside": float(pr[f < 0].sum() / tot),
                                      "guard": float(pr[(f > 0) & (f <= g0)].sum() / tot),
                                      "annulus": float(pr[(f > g0) & (f <= g1)].sum() / tot)})
        res = {"stride": stride, "input": S, "cell_px_in_224_units": stride / scale,
               "sigma_up_native_px": sigma_up(S, F), "sigma_up_theory_native_px": stride / math.sqrt(6),
               "sigma_up_224_units": sigma_up(S, F) / scale, "scaled_d_grid_native_px": dgrid}
        for name, rs in acc.items():
            res[name] = {"n": len(rs), "mean_phi_224_units": float(np.mean([r["mean_phi_native"] for r in rs]) / scale),
                         **{k: float(np.mean([r[k] for r in rs])) for k in ("inside", "guard", "annulus")}}
        out["settings"][f"s{stride}_i{S}"] = res
        print(json.dumps(res, indent=1), flush=True)
    (ROOT / "results/audit/resolution_predictions.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
