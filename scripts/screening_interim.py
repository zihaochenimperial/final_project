#!/usr/bin/env python
"""Interim read-out after the Screening search (seed 0 only; NOT a Go decision — chat-side request 2026-11-30).

For each arm at its selected scale (results/screening/selection.json): AP, SL, FPR95, top-1, differences vs region-only
(a) and part-boundary (b) at their selected scales, and for the inward-shift arms the leakage-gap closure
(SL_b - SL_x) / (SL_b - SL_a). Compared with the predictions recorded before results (ADR-025 appendix: IBS AP ~0.697 on
seed 0; exploratory F1: ~45 % closure at d = 6). Secondary read-outs registered in the ADR-025 appendix: trade ratio
r = dAP/dSL vs A and the signed distance to the A-B line in the (SL, AP) plane (positive = above = better), and one
AP-SL Pareto plot per auxiliary-scale level (png + svg; metrics only, no dataset content).
Writes results/screening/interim_seed0.{json,md} and results/screening/pareto_s{0.5,1,2}.{png,svg}.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEL = json.loads((ROOT / "results/screening/selection.json").read_text())
CLOSE = ["ibs_d0", "ibs_d4", "ibs_d6", "ibs_ignore_interior", "ibs_d6_neg"]


def signed_dist(sl, ap, A, B):
    """Perpendicular distance of (SL, AP) to the line through A and B; positive above (higher AP at equal SL)."""
    m = (B[1] - A[1]) / (B[0] - A[0])
    return (ap - A[1] - m * (sl - A[0])) / (1 + m * m) ** 0.5


def pareto_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for s in (0.5, 1.0, 2.0):
        pts = {}
        for arm in SEL["arms"]:
            p = ROOT / f"results/runs/SCR_{arm}_s0_x{s:g}.json"
            if p.exists():
                v = json.loads(p.read_text())["val"]; pts[arm] = (v["sl"], v["ap"])
        if not pts:
            continue
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for arm, (x, y) in pts.items():
            ax.scatter(x, y, s=36, color="#d1495b" if arm.startswith("ibs") else ("#2e4057" if arm in ("a", "b") else "#8d96a3"))
            ax.annotate(arm, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=8)
        if "a" in pts and "b" in pts:
            (xa, ya), (xb, yb) = pts["a"], pts["b"]
            xs = [min(v[0] for v in pts.values()) - .01, max(v[0] for v in pts.values()) + .01]
            m = (yb - ya) / (xb - xa)
            ax.plot(xs, [ya + m * (x - xa) for x in xs], "--", color="#2e4057", lw=1, label="A–B line")
            ax.legend(loc="lower right", fontsize=8)
        ax.set_xlabel("Surround leakage SL (lower is better)"); ax.set_ylabel("Part AP (higher is better)")
        ax.set_title(f"Screening, seed 0, auxiliary scale s = {s:g} (single seed, not a Go decision)", fontsize=9)
        ax.grid(alpha=.3); fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(ROOT / f"results/screening/pareto_s{s:g}.{ext}", dpi=110)
        plt.close(fig)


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
        r["trade_ratio_dAP_per_dSL_vs_a"] = r["dAP_vs_a"] / r["dSL_vs_a"] if abs(r["dSL_vs_a"]) > 1e-9 else None
        r["signed_dist_to_AB_line"] = signed_dist(v["sl"], v["ap"], (A["sl"], A["ap"]), (B["sl"], B["ap"]))
        rows[arm] = r
    out = {"note": "single seed (0) interim read-out after the search; NOT a Go decision",
           "predictions_recorded_before_results": {"ibs_AP_seed0": 0.697, "F1_exploratory_closure_d6": 0.45},
           "arms": rows}
    (ROOT / "results/screening/interim_seed0.json").write_text(json.dumps(out, indent=1))
    L = ["# Screening interim read-out (seed 0, after the search) — NOT a Go decision", "",
         "| arm | s | AP | SL | FPR95 | top-1 | ΔAP vs A | ΔSL vs A | ΔAP vs B | ΔSL vs B | closure | r = ΔAP/ΔSL | dist to A–B line |",
         "|" + "---|" * 13]
    for a, r in rows.items():
        c = f"{r['closure']:.2f}" if r.get("closure") is not None else ""
        rr = f"{r['trade_ratio_dAP_per_dSL_vs_a']:.2f}" if r.get("trade_ratio_dAP_per_dSL_vs_a") is not None else ""
        L.append(f"| {a} | {r['s']:g} | {r['AP']:.4f} | {r['SL']:.4f} | {r['FPR95']:.4f} | {r['top1']:.4f} | "
                 f"{r['dAP_vs_a']:+.4f} | {r['dSL_vs_a']:+.4f} | {r['dAP_vs_b']:+.4f} | {r['dSL_vs_b']:+.4f} | {c} | {rr} | "
                 f"{r['signed_dist_to_AB_line']:+.4f} |")
    L += ["", "closure = (SL_B − SL_arm) / (SL_B − SL_A). Predictions recorded before results: IBS AP ≈ 0.697 (seed 0, F3 "
          "on pre-fix pilot models); F1 exploratory closure ≈ 45 % at d = 6."]
    (ROOT / "results/screening/interim_seed0.md").write_text("\n".join(L) + "\n")
    pareto_plots()
    print("\n".join(L))


if __name__ == "__main__":
    main()
