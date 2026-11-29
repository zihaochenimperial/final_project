#!/usr/bin/env python
"""TASK-103: eval-v1 implementation audit (read-only; PLAN_v3 R2, R6, §5.4).

Part 1 — synthetic shapes through the real eval functions (warden.eval.metrics + warden.data.regions):
  SL, Energy-in-Mask, ARR and the LSE presence score against closed-form values.
Part 2 — unit impulse through the real upsampling (metrics.upsample_bilinear == F.interpolate bilinear,
  align_corners=False): measured sigma_up vs s/sqrt(6).
Part 3 — per-image normalisation check (is any max taken after the per-image max-normalisation of readout?).
Part 4 — energy decomposition on the six pilot checkpoints (val): E_M, E_G (0<phi<=16), E_O (16<phi<=32),
  E_far (phi>32) of the eval readout, paired by (image, part) across runs; reproduces the pilot SL exactly first.
Writes results/audit/D0_metrics_synthetic.json, results/audit/D0_energy.csv, results/audit/D0_energy_summary.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, RUN_IDS, load_ckpt, loader, pilot_summary, to_dev, val_dataset  # noqa: E402

from warden.data.regions import annulus, signed_distance  # noqa: E402
from warden.eval import metrics as M  # noqa: E402

S, G, R = 224, 16, 16


def synthetic():
    yy, xx = np.mgrid[0:S, 0:S]
    res = {}

    def sl(A, m):
        return M.surround_leakage(A, m, annulus(m, G, R))

    # half-plane, pixel-exact response: SL 0, EIM 1
    hp = xx < 112
    res["halfplane_exact"] = {"SL": sl(hp.astype(float), hp), "SL_expected": 0.0,
                              "EIM": M.energy_in_mask(hp.astype(float), hp), "EIM_expected": 1.0}
    # uniform response: SL = |O| / |M u O|
    res["halfplane_uniform"] = {"SL": sl(np.ones((S, S)), hp), "SL_expected": 16 / 128}
    disk = (xx - 112) ** 2 + (yy - 112) ** 2 < 40 ** 2
    res["disk_r40_uniform"] = {"SL": sl(np.ones((S, S)), disk),
                               "SL_expected_continuous": (72 ** 2 - 56 ** 2) / (40 ** 2 + 72 ** 2 - 56 ** 2),   # ring / (disk + ring); guard excluded
                               "note": "pixel disk vs continuous area; agreement within ~2% expected"}
    strip = (yy >= 110) & (yy < 114)
    res["strip_4px_uniform"] = {"SL": sl(np.ones((S, S)), strip), "SL_expected": 32 / 36}
    edge = (xx - 10) ** 2 + (yy - 112) ** 2 < 40 ** 2          # touches the image border
    ann = annulus(edge, G, R)
    res["disk_at_border_uniform"] = {"SL": sl(np.ones((S, S)), edge),
                                     "SL_expected_from_counts": float(ann.sum() / (ann.sum() + edge.sum())),
                                     "note": "annulus truncated by the border; definition = counts inside the image"}
    # through the real readout: cell map = 1 on cells 0..6 (half-plane aligned with x=112)
    z = np.zeros((14, 14)); z[:, :7] = 1
    A = M.readout(z, (S, S))
    res["halfplane_through_readout"] = {
        "SL": sl(A, hp), "SL_expected": 0.0,
        "why": "bilinear ramp ends at x=119.5 (cell centres 103.5/119.5); SL annulus starts at x=128 (phi>16)",
        "EIM": M.energy_in_mask(A, hp),
        "EIM_expected": float((112 - 103.5 + 0.5 * 0 + sum(1 - (x - 103.5) / 16 for x in range(104, 112)) + 104 - 8.5) / 1)
                         if False else None}
    # EIM analytic for that ramp: inside mass = 104 cols * 1 + sum_{x=104..111} (1-(x-103.5)/16); total adds x=112..119
    inside = 104 + sum(1 - (x - 103.5) / 16 for x in range(104, 112))
    total = inside + sum(1 - (x - 103.5) / 16 for x in range(112, 120))
    res["halfplane_through_readout"]["EIM_expected"] = inside / total
    # ARR uses raw max of Zbar (final.py:91) -> scale-dependent, not normalised; check function
    res["arr"] = {"value": M.absence_response_ratio([1.0, 3.0], [4.0, 4.0]), "expected": 0.5}
    # LSE presence (models/concept.py:67): (logsumexp(r*Z) - log(HW))/r ; constant map -> the constant
    Z = torch.full((1, 1, 14, 14), 2.5)
    lse = float((torch.logsumexp(5.0 * Z.flatten(2), -1) - math.log(196)) / 5.0)
    res["lse_constant_map"] = {"value": lse, "expected": 2.5}
    Z2 = torch.zeros((1, 1, 14, 14)); Z2[..., 3, 3] = 10.0
    lse2 = float((torch.logsumexp(5.0 * Z2.flatten(2), -1) - math.log(196)) / 5.0)
    res["lse_single_peak"] = {"value": lse2, "expected": float((math.log(math.exp(50) + 195) - math.log(196)) / 5)}
    for k, v in res.items():
        exp = v.get("SL_expected", v.get("expected", v.get("EIM_expected", v.get("SL_expected_from_counts"))))
        got = v.get("SL", v.get("value", v.get("EIM")))
        tol = 0.02 if "continuous" in json.dumps(v) else 1e-6
        if "SL_expected_continuous" in v:
            exp = v["SL_expected_continuous"]
        v["PASS"] = bool(abs(got - exp) <= tol * max(1, abs(exp)))
        if "EIM_expected" in v and v.get("EIM_expected") is not None:
            v["PASS"] = v["PASS"] and abs(v["EIM"] - v["EIM_expected"]) < 1e-6
    return res


def sigma_up():
    z = np.zeros((14, 14)); z[7, 7] = 1.0
    A = M.upsample_bilinear(z, (S, S))
    prof = A.sum(0); x = np.arange(S) + 0.5
    mu = (prof * x).sum() / prof.sum()
    var = (prof * (x - mu) ** 2).sum() / prof.sum()
    return {"sigma_up_measured_px": float(np.sqrt(var)), "sigma_up_theory_px": 16 / math.sqrt(6),
            "note": "1-D marginal of a unit cell impulse through metrics.upsample_bilinear (= F.interpolate, align_corners=False)"}


def normalisation_check():
    return {
        "readout": "metrics.readout divides by the per-image max (metrics.py:36-44); used only for spatial metrics",
        "SL": "ratio E_O/(E_M+E_O) -> invariant to the per-image scale: not affected",
        "presence_score": "LSE of raw Zbar (models/concept.py:67), never normalised: not affected",
        "ARR / conformal score max_z": "max of raw Zbar (final.py:84,91), not of the normalised readout: not affected",
        "pointing_game / MPPO": "argmax / ranking on readout: scale-invariant, not affected",
        "verdict": "PASS - no metric takes a max after per-image max-normalisation",
    }


@torch.no_grad()
def energy():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, cfg0 = load_ckpt("a", 0)
    ds = val_dataset(cfg0)
    parts = list(cfg0["data"]["parts"])
    Zs = {}
    for key in RUN_IDS:
        model, _ = load_ckpt(*key, dev)
        zs = [model(to_dev(b, dev)["image"])["Zbar"].float().cpu().numpy() for b in loader(ds, 64)]
        Zs[key] = np.concatenate(zs)
    rows = []
    for k in range(len(ds)):
        it = ds[k]
        for pi, p in enumerate(parts):
            m = it["mask224"][pi].numpy()
            if not (it["present"][pi] > 0 and m.any() and not m.all()):
                continue
            phi = signed_distance(m)
            reg = {"M": phi < 0, "G": (phi > 0) & (phi <= G), "O": (phi > G) & (phi <= G + R), "F": phi > G + R}
            r = {"idx": k, "part": p, **{f"area_{n}": int(v.sum()) for n, v in reg.items()}}
            for (arm, s), Z in Zs.items():
                A = M.readout(Z[k, pi], m.shape)
                for n, v in reg.items():
                    r[f"{arm}{s}_E{n}"] = float(A[v].sum())
                r[f"{arm}{s}_SL"] = M.surround_leakage(A, m, annulus(m, G, R))
            rows.append(r)
    import csv
    with open(ROOT / "results/audit/D0_energy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    # reproduce pilot SL (macro over parts of per-part mean) and decompose
    summ = {"reproduce_pilot_SL": {}, "paired_B_minus_A": {}, "paired_W_minus_A": {}, "per_area_mean": {}}
    for (arm, s) in RUN_IDS:
        per_part = [np.nanmean([r[f"{arm}{s}_SL"] for r in rows if r["part"] == p]) for p in parts]
        summ["reproduce_pilot_SL"][f"{arm}{s}"] = {"audit": float(np.nanmean(per_part)),
                                                  "pilot_json": pilot_summary(arm, s)["val"]["sl"]}
        summ["per_area_mean"][f"{arm}{s}"] = {n: float(np.mean([r[f"{arm}{s}_E{n}"] / max(r[f"area_{n}"], 1) for r in rows]))
                                             for n in "MGOF"}
    eps = 1e-6
    for tag, other in (("paired_B_minus_A", "b"), ("paired_W_minus_A", "warden")):
        for s in (0, 1):
            ok = [r for r in rows if not (math.isnan(r[f"a{s}_SL"]) or math.isnan(r[f"{other}{s}_SL"]))]
            dlogO = np.array([math.log(r[f"{other}{s}_EO"] + eps) - math.log(r[f"a{s}_EO"] + eps) for r in ok])
            dlogM = np.array([math.log(r[f"{other}{s}_EM"] + eps) - math.log(r[f"a{s}_EM"] + eps) for r in ok])
            dlogG = np.array([math.log(r[f"{other}{s}_EG"] + eps) - math.log(r[f"a{s}_EG"] + eps) for r in ok])
            dSL = np.array([r[f"{other}{s}_SL"] - r[f"a{s}_SL"] for r in ok])
            summ[tag][f"seed{s}"] = {
                "n_pairs": len(ok), "mean_dSL": float(dSL.mean()),
                "median_dlog_E_O": float(np.median(dlogO)), "median_dlog_E_M": float(np.median(dlogM)),
                "median_dlog_E_G": float(np.median(dlogG)),
                "share_pairs_E_O_up": float((dlogO > 0).mean()), "share_pairs_E_M_down": float((dlogM < 0).mean()),
                "mean_E_M_ratio": float(np.mean([r[f"{other}{s}_EM"] for r in ok]) / np.mean([r[f"a{s}_EM"] for r in ok])),
                "mean_E_O_ratio": float(np.mean([r[f"{other}{s}_EO"] for r in ok]) / np.mean([r[f"a{s}_EO"] for r in ok])),
                "note": "energies of the eval readout (normalised by each image's peak); dlog = log(other/A) per (image, part)"}
    (ROOT / "results/audit/D0_energy_summary.json").write_text(json.dumps(summ, indent=1))
    return summ


def main_synthetic_only():
    out = {"synthetic": synthetic(), "sigma_up": sigma_up(), "normalisation": normalisation_check()}
    (ROOT / "results/audit/D0_metrics_synthetic.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v.get("PASS") for k, v in out["synthetic"].items()}), out["sigma_up"])


def main():
    out = {"synthetic": synthetic(), "sigma_up": sigma_up(), "normalisation": normalisation_check()}
    (ROOT / "results/audit/D0_metrics_synthetic.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v.get("PASS") for k, v in out["synthetic"].items()}), out["sigma_up"])
    print(json.dumps(energy(), indent=1))


if __name__ == "__main__":
    main_synthetic_only() if "--synthetic-only" in sys.argv else main()
