#!/usr/bin/env python
"""Interim read-out after the Screening search (seed 0 only; NOT a Go decision — chat-side request 2026-11-30).

For each arm at its selected scale (results/screening/selection.json): AP, SL, FPR95, top-1, differences vs region-only
(a) and part-boundary (b) at their selected scales, and for the inward-shift arms the leakage-gap closure
(SL_b - SL_x) / (SL_b - SL_a). Compared with the predictions recorded before results (ADR-025 appendix: IBS AP ~0.697 on
seed 0; exploratory F1: ~45 % closure at d = 6). Writes results/screening/interim_seed0.{json,md}.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEL = json.loads((ROOT / "results/screening/selection.json").read_text())
CLOSE = ["ibs_d0", "ibs_d4", "ibs_d6", "ibs_ignore_interior", "ibs_d6_neg"]


def val(arm):
    s = SEL["arms"][arm]["chosen_s"]
    return s, json.loads((ROOT / f"results/runs/SCR_{arm}_s0_x{s:g}.json").read_text())["val"]


def main():
    rows, A, B = {}, val("a")[1], val("b")[1]
    for arm in SEL["arms"]:
        s, v = val(arm)
        r = {"s": s, "AP": v["ap"], "SL": v["sl"], "FPR95": v["fpr95_val"], "top1": v["top1"],
             "presence_bce_cal": v.get("presence_bce"),
             "dAP_vs_a": v["ap"] - A["ap"], "dSL_vs_a": v["sl"] - A["sl"], "dFPR_vs_a": v["fpr95_val"] - A["fpr95_val"],
             "dAP_vs_b": v["ap"] - B["ap"], "dSL_vs_b": v["sl"] - B["sl"], "dFPR_vs_b": v["fpr95_val"] - B["fpr95_val"]}
        if arm in CLOSE:
            gap = B["sl"] - A["sl"]
            r["closure"] = (B["sl"] - v["sl"]) / gap if abs(gap) > 1e-9 else None
        rows[arm] = r
    out = {"note": "single seed (0) interim read-out after the search; NOT a Go decision",
           "predictions_recorded_before_results": {"ibs_AP_seed0": 0.697, "F1_exploratory_closure_d6": 0.45},
           "arms": rows}
    (ROOT / "results/screening/interim_seed0.json").write_text(json.dumps(out, indent=1))
    L = ["# Screening interim read-out (seed 0, after the search) — NOT a Go decision", "",
         "| arm | s | AP | SL | FPR95 | top-1 | ΔAP vs A | ΔSL vs A | ΔAP vs B | ΔSL vs B | closure |", "|" + "---|" * 11]
    for a, r in rows.items():
        c = f"{r['closure']:.2f}" if r.get("closure") is not None else ""
        L.append(f"| {a} | {r['s']:g} | {r['AP']:.4f} | {r['SL']:.4f} | {r['FPR95']:.4f} | {r['top1']:.4f} | "
                 f"{r['dAP_vs_a']:+.4f} | {r['dSL_vs_a']:+.4f} | {r['dAP_vs_b']:+.4f} | {r['dSL_vs_b']:+.4f} | {c} |")
    L += ["", "closure = (SL_B − SL_arm) / (SL_B − SL_A). Predictions recorded before results: IBS AP ≈ 0.697 (seed 0, F3 "
          "on pre-fix pilot models); F1 exploratory closure ≈ 45 % at d = 6."]
    (ROOT / "results/screening/interim_seed0.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
