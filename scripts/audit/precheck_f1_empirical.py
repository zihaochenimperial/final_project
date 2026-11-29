#!/usr/bin/env python
"""F1, exploratory version (ADR-024): rank inward shifts with the MEASURED radial response curves (tails included).

Per part, R_A(phi) and R_B(phi) = mean eval readout by signed-distance bin of the region-only and part-boundary pilot
models (D1, mean of seeds 0/1). Model of the inward-shift arm: R_d(phi) = R_A(phi) + [R_B - R_A](phi + d_eff), i.e. the
boundary arm's excess response moved d_eff px inward (thickness-clipped per instance). Leakage is then computed per val
instance with the frozen eval-v1 SL on the 224-px map R(phi(x)). Check: d = 0 must reproduce the boundary arm's measured
SL (and R_A alone the region-only arm's) — the curves are averages over instances, the SL is per instance, so this is a
real check, not an identity. Pilot models are BEFORE the presence-head fix. Ranking only; not a gate.
Writes results/audit/precheck_F1_empirical.json.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, load_ckpt, pilot_summary, val_dataset  # noqa: E402

from warden.data.regions import annulus, clipped_shift, signed_distance  # noqa: E402
from warden.eval import metrics as M  # noqa: E402

D_GRID = [0, 4, 6]


def main():
    _, cfg = load_ckpt("a", 0)
    ds = val_dataset(cfg)
    parts = list(cfg["data"]["parts"])
    rows = list(csv.DictReader(open(ROOT / "results/audit/D1-D5/D1_radial_profile.csv")))
    prof = {}
    for arm in ("a", "b"):
        for p in parts:
            rr = [r for r in rows if r["run"] in (f"{arm}0", f"{arm}1") and r["part"] == p]
            c = sorted({float(r["phi_center_px"]) for r in rr})
            v = [np.mean([float(r["mean_readout"]) for r in rr if float(r["phi_center_px"]) == x]) for x in c]
            prof[(arm, p)] = (np.array(c), np.array(v))

    def R(arm, p, phi):
        c, v = prof[(arm, p)]
        return np.interp(phi, c, v, left=v[0], right=v[-1])

    meas = {arm: {p: float(np.mean([pilot_summary(arm, s)["val"]["sl_per_part"][p] for s in (0, 1)])) for p in parts} for arm in ("a", "b")}
    acc = {p: {"A": [], "B": [], **{d: [] for d in D_GRID}} for p in parts}
    for k in range(len(ds)):
        it = ds[k]
        for pi, p in enumerate(parts):
            m = it["mask224"][pi].numpy()
            if not (it["present"][pi] > 0 and m.any() and not m.all()):
                continue
            phi = signed_distance(m); O = annulus(m, 16, 16, phi)
            ra, rb = R("a", p, phi), R("b", p, phi)
            acc[p]["A"].append(M.surround_leakage(ra, m, O))
            acc[p]["B"].append(M.surround_leakage(rb, m, O))
            for d in D_GRID:
                de = clipped_shift(d, phi)
                rd = ra + (R("b", p, phi + de) - R("a", p, phi + de))
                acc[p][d].append(M.surround_leakage(np.clip(rd, 0, None), m, O))
    out = {"note": "EXPLORATORY ranking only; pilot models before the presence-head fix", "per_part": {}, "summary": {}}
    for p in parts:
        a = acc[p]
        out["per_part"][p] = {"measured_A": meas["a"][p], "measured_B": meas["b"][p],
                              "model_A": float(np.nanmean(a["A"])), "model_B_d0_check": float(np.nanmean(a["B"])),
                              **{f"model_ibs_d{d}": float(np.nanmean(a[d])) for d in D_GRID}}
    pp = out["per_part"]
    out["summary"] = {
        "check_mean_abs_err_A": float(np.mean([abs(pp[p]["model_A"] - pp[p]["measured_A"]) for p in parts])),
        "check_mean_abs_err_B": float(np.mean([abs(pp[p]["model_B_d0_check"] - pp[p]["measured_B"]) for p in parts])),
        **{f"macro_model_ibs_d{d}": float(np.mean([pp[p][f"model_ibs_d{d}"] for p in parts])) for d in D_GRID},
        "macro_measured_A": float(np.mean([pp[p]["measured_A"] for p in parts])),
        "macro_measured_B": float(np.mean([pp[p]["measured_B"] for p in parts])),
        **{f"share_parts_model_ibs_d{d}_le_A_plus_0.01": float(np.mean([pp[p][f"model_ibs_d{d}"] <= pp[p]["measured_A"] + 0.01 for p in parts]))
           for d in D_GRID},
        "ranking_by_macro_SL": sorted(D_GRID, key=lambda d: np.mean([pp[p][f"model_ibs_d{d}"] for p in parts]))}
    (ROOT / "results/audit/precheck_F1_empirical.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    for p in parts:
        print(p, {k: round(v, 3) for k, v in pp[p].items()})


if __name__ == "__main__":
    main()
