#!/usr/bin/env python
"""Decision 5 (2026-11-29): is d = 6 px distinguishable from 4 and 8 at stride 16, with thickness clipping (ADR-019)?

Criterion fixed BEFORE computing (calibrated on IBS_targets.json, where 0 -> 2 px collapsed at median L1 0.15 with 24 %
of pairs < 0.1): a step d -> d' is DISTINCT iff median normalised cell-occupancy L1 >= 0.25 AND <= 10 % of instances
have L1 < 0.1. Reported on all instances (clipped targets included, identical targets count as L1 = 0) and on the
instances where neither d nor d' was clipped. Also: share clipped / empty per d, per part; expressible cosine.
Writes results/audit/IBS_d_grid_6px.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, load_ckpt, val_dataset  # noqa: E402
from ibs_targets import upsample_matrix  # noqa: E402

from warden.data.regions import area_downsample, clipped_shift, inward_band, signed_distance  # noqa: E402

GRID = [0, 4, 6, 8]
L1_MIN, COLLAPSED_MAX = 0.25, 0.10


def main(n_max=1500):
    _, cfg = load_ckpt("a", 0)
    ds = val_dataset(cfg)
    parts = list(cfg["data"]["parts"])
    U, Uplus = upsample_matrix()
    rng = np.random.default_rng(0)
    inst = []
    for k in rng.permutation(len(ds)):                      # same sample as IBS_targets.json (same seed, order)
        it = ds[int(k)]
        for pi, p in enumerate(parts):
            m = it["mask224"][pi].numpy()
            if it["present"][pi] > 0 and m.any() and not m.all():
                inst.append((p, m))
        if len(inst) >= n_max:
            break
    rec = []
    for p, m in inst:
        phi = signed_distance(m)
        r = {"part": p, "depth": float(-phi[phi < 0].min())}
        for d in GRID:
            t = inward_band(m, d, 2.0, phi, clip=True)
            occ = area_downsample(t.astype(float), 16).ravel()
            r[d] = {"clipped": clipped_shift(d, phi) < d, "empty_unclipped": not inward_band(m, d, 2.0, phi).any(),
                    "occ": occ / occ.sum(), "proj": np.clip(U @ (Uplus @ t.ravel().astype(float)), 0, None),
                    "pos": int(t.sum())}
        rec.append(r)
    out = {"criterion": {"distinct_if_median_L1_ge": L1_MIN, "and_share_L1_lt_0.1_le": COLLAPSED_MAX},
           "n_instances": len(rec), "per_d": {}, "per_part_clipped": {}, "steps": []}
    for d in GRID:
        out["per_d"][d] = {"share_clipped": float(np.mean([r[d]["clipped"] for r in rec])),
                           "share_empty_without_clipping": float(np.mean([r[d]["empty_unclipped"] for r in rec])),
                           "share_empty_with_clipping": float(np.mean([r[d]["pos"] == 0 for r in rec])),
                           "mean_pos_px": float(np.mean([r[d]["pos"] for r in rec]))}
    for p in parts:
        rs = [r for r in rec if r["part"] == p]
        out["per_part_clipped"][p] = {"n": len(rs), "median_depth_px": float(np.median([r["depth"] for r in rs])),
                                      **{f"d{d}": float(np.mean([r[d]["clipped"] for r in rs])) for d in GRID}}
    for a, b in ((0, 4), (4, 6), (6, 8), (4, 8)):
        res = {"from_px": a, "to_px": b}
        for scope, rs in (("all_instances", rec), ("neither_clipped", [r for r in rec if not r[a]["clipped"] and not r[b]["clipped"]])):
            l1 = np.array([np.abs(r[a]["occ"] - r[b]["occ"]).sum() for r in rs])
            cos = np.array([r[a]["proj"] @ r[b]["proj"] / (np.linalg.norm(r[a]["proj"]) * np.linalg.norm(r[b]["proj"]) + 1e-12) for r in rs])
            med, coll = float(np.median(l1)), float(np.mean(l1 < 0.1))
            res[scope] = {"n": len(rs), "median_L1": med, "share_L1_lt_0.1": coll, "median_expressible_cosine": float(np.median(cos)),
                          "DISTINCT": bool(med >= L1_MIN and coll <= COLLAPSED_MAX)}
        out["steps"].append(res)
    (ROOT / "results/audit/IBS_d_grid_6px.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("per_d", "steps")}, indent=1))
    print(json.dumps(out["per_part_clipped"], indent=1))


if __name__ == "__main__":
    main()
