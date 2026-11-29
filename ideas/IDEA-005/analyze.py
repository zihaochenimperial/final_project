#!/usr/bin/env python
"""IDEA-005 frozen decision rule (see ideas/cards/IDEA-005.md). Reads val only; writes verdict.json / verdict.md."""
import csv
import json
import math
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/vibe/IDEA-005/runs"
SEEDS, DELTA_SL = (0, 1), 0.02
EQ = {"sl": 0.02, "ap": 0.02, "fpr": 0.03}


def load(arm, s):
    return json.loads((RUNS / f"PILOT5_{arm}_r18_s{s}.json").read_text())["val"]


def gains(x, ref):  # positive = x better than ref
    return {"sl": ref["sl"] - x["sl"], "ap": x["ap"] - ref["ap"], "fpr": ref["fpr95_val"] - x["fpr95_val"]}


def main():
    V = {(a, s): load(a, s) for a in ("a", "b", "warden") for s in SEEDS}
    gw = {s: gains(V["warden", s], V["a", s]) for s in SEEDS}
    gb = {s: gains(V["b", s], V["a", s]) for s in SEEDS}
    npos = {s: sum(v > 0 for v in gw[s].values()) for s in SEEDS}
    mean_dsl = sum(gw[s]["sl"] for s in SEEDS) / len(SEEDS)
    if all(npos[s] >= 2 for s in SEEDS) and mean_dsl >= DELTA_SL:
        verdict = "GREEN"
    elif all(gw[s]["sl"] <= 0 and npos[s] < 2 for s in SEEDS):
        verdict = "RED"
    else:
        verdict = "YELLOW"

    prior = {r["part"]: r for r in csv.DictReader(open(ROOT / "results/prereg/theta_table.csv"))}
    parts = [p for p in V["a", 0]["sl_per_part"]]
    dsl_part = {p: sum(V["a", s]["sl_per_part"][p] - V["warden", s]["sl_per_part"][p] for s in SEEDS) / len(SEEDS)
                for p in parts}
    ok = [p for p in parts if not math.isnan(dsl_part[p])]
    rho, pval = spearmanr([float(prior[p]["pred_score"]) for p in ok], [dsl_part[p] for p in ok])
    small = {p: dsl_part[p] for p in ok if float(prior[p]["median_s"]) < 2}
    seed_noise = {a: {k: abs(V[a, 0][k] - V[a, 1][k]) for k in ("top1", "sl", "ap", "fpr95_val")}
                  for a in ("a", "b", "warden")}
    out = {
        "verdict": verdict, "rule": "card ideas/cards/IDEA-005.md (frozen)",
        "warden_vs_a": {"per_seed": gw, "n_improved": npos, "mean_dSL": mean_dsl},
        "descriptive": {
            "b_vs_a": {"per_seed": gb, "equivalence_bounds": EQ,
                       "within_bounds": {s: {k: abs(v) <= EQ[k] for k, v in gb[s].items()} for s in SEEDS}},
            "top1_warden_minus_a_pp": {s: 100 * (V["warden", s]["top1"] - V["a", s]["top1"]) for s in SEEDS},
            "dSL_per_part": dsl_part,
            "spearman_pred_vs_dSL": {"rho": rho, "p": pval, "n_parts": len(ok)},
            "dSL_small_parts_s_lt_2": small,
            "seed_abs_diff": seed_noise,
        },
        "raw": {f"{a}_s{s}": {k: V[a, s][k] for k in ("top1", "sl", "ap", "fpr95_val")} for (a, s) in V},
    }
    d = ROOT / "results/vibe/IDEA-005"
    (d / "verdict.json").write_text(json.dumps(out, indent=1, default=float))
    L = [f"# IDEA-005 verdict: **{verdict}**", "", "| run | top1 | SL↓ | AP↑ | FPR95↓ |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['top1']:.4f} | {v['sl']:.4f} | {v['ap']:.4f} | {v['fpr95_val']:.4f} |" for k, v in out["raw"].items()]
    L += ["", "| seed | ΔSL (W−A) | ΔAP | ΔFPR | #improved | B: ΔSL | ΔAP | ΔFPR |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {s} | {gw[s]['sl']:+.4f} | {gw[s]['ap']:+.4f} | {gw[s]['fpr']:+.4f} | {npos[s]} | "
          f"{gb[s]['sl']:+.4f} | {gb[s]['ap']:+.4f} | {gb[s]['fpr']:+.4f} |" for s in SEEDS]
    L += ["", f"mean ΔSL = {mean_dsl:+.4f} (threshold {DELTA_SL}); Spearman(pred, ΔSL per part) = {rho:+.2f} (p={pval:.2f}, n={len(ok)})"]
    (d / "verdict.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
