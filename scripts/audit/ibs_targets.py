#!/usr/bin/env python
"""TASK-108 analysis: are inward shifts d distinguishable at stride 16? (PLAN_v3 §4.2; val masks only, no model)

For each present (image, part) with a mask, and d in the primary grid {0, 2, 4, 8} px and the fallback {0, 4, 8, 16}:
  * positive pixels, share of instances whose band is empty (thin parts)
  * cell occupancy (area_downsample, stride 16), normalised to a distribution; L1 distance between consecutive d
  * the part a 14x14 map can EXPRESS: least-squares projection of the 224-px target onto bilinearly upsampled
    14x14 maps (the loss compares sigmoid(upsampled Z) with the target); cosine between consecutive d, and the mean
    signed distance of the projected mass (how far inside the part the learnable target actually sits)
Also: arm b's target and the misplaced contour (16 px) — pixel counts and overlap with the true part.
Writes results/audit/IBS_targets.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, load_ckpt, val_dataset  # noqa: E402

from warden.data.regions import area_downsample, contour_band, inward_band, misplaced_contour, signed_distance  # noqa: E402
from warden.eval.metrics import upsample_bilinear  # noqa: E402

GRIDS = {"primary_0_2_4_8": [0, 2, 4, 8], "fallback_0_4_8_16": [0, 4, 8, 16], "option_0_4_8_12": [0, 4, 8, 12]}
S, STRIDE, F = 224, 16, 14


def upsample_matrix():
    U = np.zeros((S * S, F * F))
    for j in range(F * F):
        e = np.zeros(F * F); e[j] = 1
        U[:, j] = upsample_bilinear(e.reshape(F, F), (S, S)).ravel()
    return U, np.linalg.pinv(U.T @ U) @ U.T


def main(n_max=1500):
    _, cfg = load_ckpt("a", 0)
    ds = val_dataset(cfg)
    parts = list(cfg["data"]["parts"])
    U, Uplus = upsample_matrix()
    rng = np.random.default_rng(0)
    inst = []
    for k in rng.permutation(len(ds)):
        it = ds[int(k)]
        for pi, p in enumerate(parts):
            m = it["mask224"][pi].numpy()
            if it["present"][pi] > 0 and m.any() and not m.all():
                inst.append((int(k), p, m))
        if len(inst) >= n_max:
            break
    ds_ids = {k: ds.recs[k].id for k, _, _ in inst}
    acc = {d: {"pos": [], "empty": 0, "occ": [], "proj": [], "proj_depth": []} for d in sorted({x for g in GRIDS.values() for x in g})}
    bc = {"b_pos": [], "cprime_pos": [], "cprime_in_mask": [], "cprime_on_true_contour": [], "b_proj_depth": []}
    for k, p, m in inst:
        phi = signed_distance(m)
        b = contour_band(m, 2.0, phi)
        cp = misplaced_contour(b, 16, f"{ds_ids[k]}:{p}")
        bc["b_pos"].append(int(b.sum())); bc["cprime_pos"].append(int(cp.sum()))
        bc["cprime_in_mask"].append(float((cp & m).sum() / max(cp.sum(), 1)))
        bc["cprime_on_true_contour"].append(float((cp & b).sum() / max(cp.sum(), 1)))
        pb = U @ (Uplus @ b.ravel().astype(float)); pb = np.clip(pb, 0, None)
        bc["b_proj_depth"].append(float((pb * phi.ravel()).sum() / max(pb.sum(), 1e-9)))
        for d, a in acc.items():
            t = inward_band(m, d, 2.0, phi)
            a["pos"].append(int(t.sum()))
            if not t.any():
                a["empty"] += 1; a["occ"].append(None); a["proj"].append(None); continue
            occ = area_downsample(t.astype(float), STRIDE).ravel()
            a["occ"].append(occ / occ.sum())
            pr = np.clip(U @ (Uplus @ t.ravel().astype(float)), 0, None)
            a["proj"].append(pr)
            a["proj_depth"].append(float((pr * phi.ravel()).sum() / max(pr.sum(), 1e-9)))
    out = {"n_instances": len(inst), "per_d": {}, "grids": {}, "b_vs_cprime": {}}
    for d, a in acc.items():
        out["per_d"][d] = {"mean_pos_px": float(np.mean(a["pos"])), "share_empty": a["empty"] / len(inst),
                           "expressible_mass_mean_phi_px": float(np.mean(a["proj_depth"]))}
    for gname, g in GRIDS.items():
        steps = []
        for d0, d1 in zip(g[:-1], g[1:]):
            l1, cos = [], []
            for o0, o1, p0, p1 in zip(acc[d0]["occ"], acc[d1]["occ"], acc[d0]["proj"], acc[d1]["proj"]):
                if o0 is None or o1 is None:
                    continue
                l1.append(float(np.abs(o0 - o1).sum()))
                cos.append(float(p0 @ p1 / (np.linalg.norm(p0) * np.linalg.norm(p1) + 1e-12)))
            steps.append({"from_px": d0, "to_px": d1, "n_pairs_both_nonempty": len(l1),
                          "cell_occupancy_L1_median": float(np.median(l1)), "cell_occupancy_L1_p10": float(np.percentile(l1, 10)),
                          "expressible_cosine_median": float(np.median(cos)), "expressible_cosine_p90": float(np.percentile(cos, 90)),
                          "share_pairs_collapsed(L1<0.1)": float(np.mean(np.array(l1) < 0.1))})
        out["grids"][gname] = steps
    out["b_vs_cprime"] = {"b_mean_pos_px": float(np.mean(bc["b_pos"])), "cprime_mean_pos_px": float(np.mean(bc["cprime_pos"])),
                          "pos_count_rel_diff_aggregate": float(abs(np.sum(bc["cprime_pos"]) - np.sum(bc["b_pos"])) / np.sum(bc["b_pos"])),
                          "share_instances_count_diff_gt_5pct": float(np.mean([abs(c - b) / b > 0.05 for b, c in zip(bc["b_pos"], bc["cprime_pos"])])),
                          "cprime_share_inside_true_mask": float(np.mean(bc["cprime_in_mask"])),
                          "cprime_share_on_true_contour": float(np.mean(bc["cprime_on_true_contour"])),
                          "b_expressible_mass_mean_phi_px": float(np.mean(bc["b_proj_depth"]))}
    (ROOT / "results/audit/IBS_targets.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
