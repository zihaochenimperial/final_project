#!/usr/bin/env python
"""Screening precheck F1 / F2 (chat-side request, 2026-11-29). Val masks + pilot numbers only; no training.

F1  predicted SL of the inward-shift arm per part and d (0/4/6/8, thickness-clipped):
    kernel = Gaussian with the per-part sigma_b fitted on the REGION-ONLY pilot models (D1, mean of 2 seeds);
    response = M*k + rho_p * T*k (region term + boundary-band term), rho_p fitted per part so that the same model
    reproduces the part-boundary arm's measured SL (target T = |phi| <= 1); validation: rho = 0 must reproduce the
    region-only arm's measured SL without any fitting. SL computed with the frozen eval-v1 function on the 224-px map
    (readout normalisation is scale-free for SL). Also the band-only variant (response = T*k).
    Reports, per d, the share of parts with predicted SL(d) <= measured region-only SL + 0.01.
F2  part thickness (max inside distance) distribution; per d the share of instances / images / parts whose band is kept
    at the intended d (not clipped).
Writes results/audit/precheck_F1.json, results/audit/precheck_F2.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, load_ckpt, pilot_summary, val_dataset  # noqa: E402

from warden.data.regions import annulus, clipped_shift, contour_band, inward_band, signed_distance  # noqa: E402
from warden.eval import metrics as M  # noqa: E402

D_GRID = [0, 4, 6, 8]
RHOS = np.r_[0.0, np.logspace(-2, 2, 41)]


def main():
    _, cfg = load_ckpt("a", 0)
    ds = val_dataset(cfg)
    parts = list(cfg["data"]["parts"])
    fits = list(csv.DictReader(open(ROOT / "results/audit/D1-D5/D1_sigma_fit.csv")))
    sigma = {p: float(np.mean([float(r["sigma_b_px"]) for r in fits if r["arm"] == "a" and r["part"] == p and r["sigma_b_px"]]))
             for p in parts}
    meas = {arm: {p: float(np.mean([pilot_summary(arm, s)["val"]["sl_per_part"][p] for s in (0, 1)])) for p in parts}
            for arm in ("a", "b")}
    inst = {p: [] for p in parts}
    f2 = {p: [] for p in parts}
    img_ok = {d: [] for d in D_GRID}
    for k in range(len(ds)):
        it = ds[k]
        ok_img = {d: True for d in D_GRID}; any_part = False
        for pi, p in enumerate(parts):
            m = it["mask224"][pi].numpy()
            if not (it["present"][pi] > 0 and m.any() and not m.all()):
                continue
            any_part = True
            phi = signed_distance(m)
            depth = float(-phi[phi < 0].min())
            kept = {d: clipped_shift(d, phi) >= d for d in D_GRID}
            f2[p].append({"depth": depth, **{f"kept_d{d}": kept[d] for d in D_GRID}})
            for d in D_GRID:
                ok_img[d] &= kept[d]
            O = annulus(m, 16, 16, phi)
            s = sigma[p]
            Mk = gaussian_filter(m.astype(float), s)
            Bk = gaussian_filter(contour_band(m, 2.0, phi).astype(float), s)
            Ik = {d: gaussian_filter(inward_band(m, d, 2.0, phi, clip=True).astype(float), s) for d in D_GRID}
            # normalise each component to unit mass so rho is a mass ratio
            Mk /= Mk.sum(); Bk /= Bk.sum()
            Ik = {d: v / v.sum() for d, v in Ik.items()}
            inst[p].append({"M": Mk, "B": Bk, "I": Ik, "m": m, "O": O})
        if any_part:
            for d in D_GRID:
                img_ok[d].append(ok_img[d])

    def sl(A, r):
        return M.surround_leakage(A, r["m"], r["O"])

    out = {"kernel_sigma_px_from_region_only": sigma, "measured_SL": meas, "per_part": {}, "per_d": {}}
    for p in parts:
        rs = inst[p]
        pred_a = float(np.nanmean([sl(r["M"], r) for r in rs]))
        curve = [float(np.nanmean([sl(r["M"] + rho * r["B"], r) for r in rs])) for rho in RHOS]
        j = int(np.argmin([abs(c - meas["b"][p]) for c in curve]))
        rho = float(RHOS[j])
        res = {"n": len(rs), "sigma_px": sigma[p], "pred_SL_region_only_no_fit": pred_a, "measured_SL_region_only": meas["a"][p],
               "rho_fitted_on_boundary_arm": rho, "pred_SL_boundary_arm_fitted": curve[j], "measured_SL_boundary_arm": meas["b"][p],
               "max_SL_reachable_by_rho": max(curve)}
        for d in D_GRID:
            res[f"pred_SL_ibs_d{d}_mixture"] = float(np.nanmean([sl(r["M"] + rho * r["I"][d], r) for r in rs]))
            res[f"pred_SL_ibs_d{d}_band_only"] = float(np.nanmean([sl(r["I"][d], r) for r in rs]))
        res["pred_SL_boundary_band_only"] = float(np.nanmean([sl(r["B"], r) for r in rs]))
        out["per_part"][p] = res
    thr = {p: meas["a"][p] + 0.01 for p in parts}
    for d in D_GRID:
        mix = [out["per_part"][p][f"pred_SL_ibs_d{d}_mixture"] <= thr[p] for p in parts]
        band = [out["per_part"][p][f"pred_SL_ibs_d{d}_band_only"] <= thr[p] for p in parts]
        out["per_d"][d] = {"share_parts_pred_SL_le_A_plus_0.01_mixture": float(np.mean(mix)),
                           "parts_passing_mixture": [p for p, ok in zip(parts, mix) if ok],
                           "share_parts_pred_SL_le_A_plus_0.01_band_only": float(np.mean(band))}
    a_err = [out["per_part"][p]["pred_SL_region_only_no_fit"] - meas["a"][p] for p in parts]
    out["validation_region_only"] = {"mean_error": float(np.mean(a_err)), "mean_abs_error": float(np.mean(np.abs(a_err))),
                                     "spearman_pred_vs_measured": float(__import__("scipy.stats", fromlist=["spearmanr"]).spearmanr(
                                         [out["per_part"][p]["pred_SL_region_only_no_fit"] for p in parts], [meas["a"][p] for p in parts]).statistic)}
    (ROOT / "results/audit/precheck_F1.json").write_text(json.dumps(out, indent=1))

    f2o = {"per_part": {}, "per_d": {}}
    for p in parts:
        dep = np.array([r["depth"] for r in f2[p]])
        f2o["per_part"][p] = {"n": len(dep), **{f"depth_q{q}": float(np.percentile(dep, q)) for q in (10, 25, 50, 75, 90)},
                              **{f"kept_share_d{d}": float(np.mean([r[f"kept_d{d}"] for r in f2[p]])) for d in D_GRID}}
    allr = [r for p in parts for r in f2[p]]
    for d in D_GRID:
        f2o["per_d"][d] = {"instances_kept": float(np.mean([r[f"kept_d{d}"] for r in allr])),
                           "images_all_parts_kept": float(np.mean(img_ok[d])),
                           "parts_with_majority_kept": float(np.mean([f2o["per_part"][p][f"kept_share_d{d}"] >= 0.5 for p in parts])),
                           "parts_with_majority_kept_list": [p for p in parts if f2o["per_part"][p][f"kept_share_d{d}"] >= 0.5]}
    (ROOT / "results/audit/precheck_F2.json").write_text(json.dumps(f2o, indent=1))
    print(json.dumps({"validation": out["validation_region_only"], "per_d": out["per_d"]}, indent=1))
    for p in parts:
        r = out["per_part"][p]
        print(p, "sig %.1f" % r["sigma_px"], "A pred/meas %.3f/%.3f" % (r["pred_SL_region_only_no_fit"], r["measured_SL_region_only"]),
              "B fit/meas %.3f/%.3f rho %.2f" % (r["pred_SL_boundary_arm_fitted"], r["measured_SL_boundary_arm"], r["rho_fitted_on_boundary_arm"]),
              "IBS mix", [round(r[f"pred_SL_ibs_d{d}_mixture"], 3) for d in D_GRID])
    print(json.dumps(f2o["per_d"], indent=1))


if __name__ == "__main__":
    main()
