#!/usr/bin/env python
"""TASK-105: inference-only diagnostics on the six pilot checkpoints (val only; PLAN_v3 R3, R4, R5, R13).

D1  radial response profile by signed distance phi (4-px bins), per run x part; fit a blurred-step model
    f(phi) = a * Phi(-(phi - c) / sigma) + b  -> sigma_b; effective cell counts of the SL annulus.
D2  presence score variants from the same concept map: LSE (r = 5, as trained), max, top-4 mean -> AP; do the
    arm differences survive a change of pooling?
D3  occlusion: fill (per-image channel mean) the contour band |phi| <= 4, the interior phi < -4, or a random
    same-area region far from the part (phi > 32); paired change of the part's presence logit.
D4  per (image, part): cell-level scalar deflection D, gap m_I - m_O, v_I + v_O (I / annulus cells, g = r = 1 cell),
    SL, presence logit -> rank correlations, for every run (WARDEN was trained to raise D).
D5  theta: confirm the pre-registered cos^2 theta is the whitened angle and the identity D(w) = D* cos^2 holds
    numerically; does whitened cos^2 (or the pre-registered score) predict per-part gains?
Outputs: results/audit/D1-D5/*.csv|json.
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import curve_fit
from scipy.special import ndtr
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, RUN_IDS, load_ckpt, loader, pilot_summary, to_dev, val_dataset  # noqa: E402

from warden.data.regions import annulus, signed_distance  # noqa: E402
from warden.eval import metrics as M  # noqa: E402
from warden.theory import deflection as T  # noqa: E402

OUT = ROOT / "results/audit/D1-D5"
BINS = np.arange(-48, 68, 4)                       # phi bin edges (px)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def write_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


@torch.no_grad()
def forward_all(ds):
    Z, P = {}, {}
    for key in RUN_IDS:
        model, _ = load_ckpt(*key, DEV)
        zs, ps = [], []
        for b in loader(ds, 64):
            o = model(to_dev(b, DEV)["image"])
            zs.append(o["Zbar"].float().cpu().numpy()); ps.append(o["presence"].float().cpu().numpy())
        Z[key], P[key] = np.concatenate(zs), np.concatenate(ps)
    return Z, P


def step_model(phi, a, c, s, b):
    return a * ndtr(-(phi - c) / s) + b


def d1_d4(ds, parts, Z, P):
    prof = {key: {p: [np.zeros(len(BINS) - 1), np.zeros(len(BINS) - 1)] for p in parts} for key in RUN_IDS}
    d4, cells_O = [], []
    for k in range(len(ds)):
        it = ds[k]
        for pi, p in enumerate(parts):
            m = it["mask224"][pi].numpy()
            if not (it["present"][pi] > 0 and m.any() and not m.all()):
                continue
            phi = signed_distance(m)
            idx = np.digitize(phi, BINS) - 1
            ok = (idx >= 0) & (idx < len(BINS) - 1)
            I = it["I"][pi].numpy() > 0; O = it["O"][pi].numpy() > 0
            cells_O.append({"part": p, "O_cells": int(O.sum()), "I_cells": int(I.sum()),
                            "SL_annulus_px": int(annulus(m, 16, 16).sum())})
            for key in RUN_IDS:
                A = M.readout(Z[key][k, pi], m.shape)
                prof[key][p][0] += np.bincount(idx[ok], weights=A[ok], minlength=len(BINS) - 1)
                prof[key][p][1] += np.bincount(idx[ok], minlength=len(BINS) - 1)
                z = Z[key][k, pi]
                if I.sum() >= 2 and O.sum() >= 2:
                    d4.append({"run": f"{key[0]}{key[1]}", "arm": key[0], "seed": key[1], "idx": k, "part": p,
                               "D": T.scalar_deflection(z[I], z[O]), "gap": float(z[I].mean() - z[O].mean()),
                               "var_sum": float(z[I].var() + z[O].var()),
                               "SL": M.surround_leakage(A, m, annulus(m, 16, 16)), "logit": float(P[key][k, pi])})
    rows, fits = [], []
    centers = (BINS[:-1] + BINS[1:]) / 2
    for key in RUN_IDS:
        for p in parts + ["ALL"]:
            if p == "ALL":
                s = sum(prof[key][q][0] for q in parts); n = sum(prof[key][q][1] for q in parts)
            else:
                s, n = prof[key][p]
            mean = s / np.maximum(n, 1)
            for c, v, nn in zip(centers, mean, n):
                rows.append({"run": f"{key[0]}{key[1]}", "part": p, "phi_center_px": c, "mean_readout": v, "n_px": int(nn)})
            try:
                popt, _ = curve_fit(step_model, centers, mean, p0=[mean.max(), 0.0, 8.0, 0.0],
                                    bounds=([0, -32, 0.5, -1], [2, 32, 64, 1]))
                fits.append({"run": f"{key[0]}{key[1]}", "arm": key[0], "seed": key[1], "part": p, "amp": popt[0],
                             "edge_shift_px": popt[1], "sigma_b_px": popt[2], "floor": popt[3],
                             "rmse": float(np.sqrt(np.mean((step_model(centers, *popt) - mean) ** 2)))})
            except RuntimeError:
                fits.append({"run": f"{key[0]}{key[1]}", "arm": key[0], "seed": key[1], "part": p, "amp": "", "edge_shift_px": "",
                             "sigma_b_px": "", "floor": "", "rmse": "fit failed"})
    write_csv("D1_radial_profile.csv", rows); write_csv("D1_sigma_fit.csv", fits)
    cO = {p: {"mean_O_cells": float(np.mean([r["O_cells"] for r in cells_O if r["part"] == p])),
              "mean_I_cells": float(np.mean([r["I_cells"] for r in cells_O if r["part"] == p])),
              "mean_SL_annulus_cells_equiv": float(np.mean([r["SL_annulus_px"] for r in cells_O if r["part"] == p]) / 256)}
          for p in parts}
    (OUT / "D1_effective_cells.json").write_text(json.dumps(cO, indent=1))
    write_csv("D4_per_instance.csv", d4)
    corr = []
    for run in sorted({r["run"] for r in d4}):
        rs = [r for r in d4 if r["run"] == run and not math.isnan(r["SL"])]
        for a, b in (("D", "SL"), ("gap", "SL"), ("var_sum", "SL"), ("D", "logit"), ("gap", "logit")):
            rho, pv = spearmanr([r[a] for r in rs], [r[b] for r in rs])
            corr.append({"run": run, "x": a, "y": b, "spearman": rho, "p": pv, "n": len(rs)})
        corr.append({"run": run, "x": "median_D", "y": "", "spearman": float(np.median([r["D"] for r in rs])), "p": "", "n": len(rs)})
    write_csv("D4_correlations.csv", corr)
    return fits, cO, corr


def d2(ds, parts, Z, P):
    present = np.stack([ds[k]["present"].numpy() for k in range(len(ds))]) if not hasattr(ds, "_pres") else ds._pres
    rows = []
    for key in RUN_IDS:
        z = Z[key].reshape(*Z[key].shape[:2], -1)
        scores = {"lse_r5": P[key], "max": z.max(-1), "top4_mean": np.sort(z, -1)[..., -4:].mean(-1)}
        for name, s in scores.items():
            aps = [M.average_precision(s[:, i], present[:, i] > 0) for i in range(len(parts))]
            rows.append({"run": f"{key[0]}{key[1]}", "arm": key[0], "seed": key[1], "score": name, "AP_macro": float(np.nanmean(aps)),
                         **{f"AP_{p}": a for p, a in zip(parts, aps)}})
    write_csv("D2_presence_pooling.csv", rows)
    diff = []
    for name in ("lse_r5", "max", "top4_mean"):
        for s in (0, 1):
            g = {r["arm"]: r["AP_macro"] for r in rows if r["score"] == name and r["seed"] == s}
            diff.append({"score": name, "seed": s, "B_minus_A": g["b"] - g["a"], "W_minus_A": g["warden"] - g["a"]})
    write_csv("D2_arm_differences.csv", diff)
    return diff


@torch.no_grad()
def d3(ds, parts, n_inst=600, seed=0):
    rng = np.random.default_rng(seed)
    inst = [(k, pi) for k in range(len(ds)) for pi in range(len(parts))
            if ds.recs and False] or None
    # collect present instances with a usable mask
    cand = []
    for k in range(len(ds)):
        it = ds[k]
        for pi in range(len(parts)):
            m = it["mask224"][pi].numpy()
            if it["present"][pi] > 0 and m.sum() > 64 and not m.all():
                cand.append((k, pi))
    pick = [cand[i] for i in rng.choice(len(cand), size=min(n_inst, len(cand)), replace=False)]
    models = {key: load_ckpt(*key, DEV)[0] for key in RUN_IDS}
    rows = []
    for k, pi in pick:
        it = ds[k]
        img = it["image"]; m = it["mask224"][pi].numpy(); phi = signed_distance(m)
        regions = {"contour_band": np.abs(phi) <= 4, "interior": phi < -4, "outer_ring_4_32": (phi > 4) & (phi <= 32)}
        far = phi > 32
        area = int(regions["interior"].sum()) or int(regions["contour_band"].sum())
        # random same-area blob: the interior (or band) translated into the far region
        src = regions["interior"] if regions["interior"].sum() else regions["contour_band"]
        blob = None
        for _ in range(50):
            dy, dx = rng.integers(-224, 224, size=2)
            cand_b = np.roll(src, (dy, dx), axis=(0, 1))
            if (cand_b & ~far).sum() <= 0.05 * cand_b.sum():
                blob = cand_b; break
        if blob is not None:
            regions["random_far_same_area"] = blob
        mean = img.mean((1, 2), keepdim=True)
        batch = [img]
        names = list(regions)
        for n in names:
            x = img.clone(); msk = torch.from_numpy(regions[n])
            x[:, msk] = mean.expand_as(x)[:, msk]
            batch.append(x)
        xb = torch.stack(batch).to(DEV)
        for key, model in models.items():
            pres = model(xb)["presence"][:, pi].float().cpu().numpy()
            r = {"run": f"{key[0]}{key[1]}", "arm": key[0], "seed": key[1], "idx": k, "part": parts[pi], "area_px": area,
                 "logit_clean": float(pres[0])}
            for j, n in enumerate(names):
                r[f"drop_{n}"] = float(pres[0] - pres[j + 1])
            rows.append(r)
    write_csv("D3_occlusion.csv", rows)
    summ = []
    for key in RUN_IDS:
        rs = [r for r in rows if r["run"] == f"{key[0]}{key[1]}"]
        summ.append({"run": f"{key[0]}{key[1]}", **{f"mean_drop_{n}": float(np.mean([r[f'drop_{n}'] for r in rs if f'drop_{n}' in r]))
                                                   for n in ("contour_band", "interior", "outer_ring_4_32", "random_far_same_area")},
                     "n": len(rs)})
    write_csv("D3_summary.csv", summ)
    return summ


def d5(parts):
    rng = np.random.default_rng(0)
    d = 32
    A = rng.normal(size=(d, d)); SI = A @ A.T / d + np.eye(d) * 0.1
    B = rng.normal(size=(d, d)); SO = B @ B.T / d + np.eye(d) * 0.1
    mI, mO = rng.normal(size=d), rng.normal(size=d)
    _, Dstar = T.optimal_filter(mI, mO, SI, SO)
    errs = []
    for _ in range(100):
        w = rng.normal(size=d)
        errs.append(abs(T.deflection(w, mI, mO, SI, SO) - Dstar * T.cos2_theta(w, mI, mO, SI, SO)) / Dstar)
    # Euclidean angle for contrast (what R5 warns against)
    w = rng.normal(size=d); delta = mI - mO
    eu = float((w @ delta) ** 2 / ((w @ w) * (delta @ delta)))
    identity = {"max_rel_error_identity_whitened": float(max(errs)),
                "example_cos2_whitened": T.cos2_theta(w, mI, mO, SI, SO), "example_cos2_euclidean": eu,
                "D_over_Dstar_same_example": T.deflection(w, mI, mO, SI, SO) / Dstar,
                "prereg_uses": "src/warden/theory/deflection.py:40-45 (S^1/2 w vs S^-1/2 Delta, S = Sigma_I + Sigma_O + ridge) -> whitened, ridge-consistent"}
    prior = {r["part"]: r for r in csv.DictReader(open(ROOT / "results/prereg/theta_table.csv"))}
    gains = {}
    for other in ("b", "warden"):
        g = {p: np.mean([pilot_summary("a", s)["val"]["sl_per_part"][p] - pilot_summary(other, s)["val"]["sl_per_part"][p]
                         for s in (0, 1)]) for p in parts}
        ap = {p: np.mean([pilot_summary(other, s)["val"]["ap_per_part"][p] - pilot_summary("a", s)["val"]["ap_per_part"][p]
                          for s in (0, 1)]) for p in parts}
        gains[other] = (g, ap)
    pred = []
    for name, f in (("1-cos2_whitened", lambda r: 1 - float(r["cos2_theta"])), ("log_s", lambda r: math.log(float(r["median_s"]))),
                    ("q", lambda r: float(r["median_q"])), ("prereg_score", lambda r: float(r["pred_score"]))):
        for other, (g, ap) in gains.items():
            x = [f(prior[p]) for p in parts]
            r1 = spearmanr(x, [g[p] for p in parts]); r2 = spearmanr(x, [ap[p] for p in parts])
            pred.append({"predictor": name, "comparison": f"{other}_vs_a", "rho_vs_SL_gain": r1.statistic, "p_SL": r1.pvalue,
                         "rho_vs_AP_gain": r2.statistic, "p_AP": r2.pvalue, "n_parts": len(parts)})
    write_csv("D5_theta_prediction.csv", pred)
    (OUT / "D5_identity.json").write_text(json.dumps(identity, indent=1))
    return identity, pred


def main():
    _, cfg = load_ckpt("a", 0)
    if "--d3-only" in sys.argv:
        print(json.dumps(d3(val_dataset(cfg), list(cfg["data"]["parts"])), indent=1)); return
    ds = val_dataset(cfg)
    parts = list(cfg["data"]["parts"])
    Z, P = forward_all(ds)
    res = {}
    res["d5"] = d5(parts)
    res["d2"] = d2(ds, parts, Z, P)
    res["d1_d4"] = d1_d4(ds, parts, Z, P)
    res["d3"] = d3(ds, parts)
    print(json.dumps(res, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
