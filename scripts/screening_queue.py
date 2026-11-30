#!/usr/bin/env python
"""Screening Gate queue (chat-side decision 2026-11-29 23:20; ADR-017..020, ADR-024 drafts). Resumable: re-run the
same command at any time; finished runs are skipped and an interrupted run continues from its last epoch.

  phase 1  sanity      a, b at s = 1 (seed 0)  -> report calibrated presence BCE vs base rate (ADR-027, not a gate)
  phase 2  search      every arm x s in {0.5, 1, 2} on seed 0 (s = 1 for all arms first, then 0.5, then 2)
  phase 3  selection   per arm: among s with top-1 >= a(s=1, seed 0) top-1 - 0.005, highest val AP; ties -> |log s| min
  phase 4  final       chosen s, seeds 1 and 2
Stops (and exits non-zero) on: a failed run, NaN/inf or divergence
(train CE at the end above its value at step 0, or val top-1 < 0.5), cumulative GPU time of this queue > 45 h.
Outputs: results/runs/SCR_<arm>_s<seed>_x<s>.json, results/screening/{sanity,selection}.json.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ARMS = ["a", "a_budget", "b", "b_ignore_interior", "c", "c_prime", "ibs_d0", "ibs_d4", "ibs_d6", "ibs_ignore_interior",
        "ibs_d6_neg"]                                   # ADR-025 diagnostic arm
SCALES = [1.0, 0.5, 2.0]
SEEDS_FINAL = [1, 2]
GPU_H_CAP = 45.0
OUT = ROOT / "results/runs"
COMMON = ["model=r18", "wandb.mode=disabled", "data.edge_dir=cache/pidinet/table5_80860ac267", "phase=1"]


def log(msg):
    print(f"[screening {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def overrides(arm, seed, s):
    return [f"arm={arm}", f"seed={seed}", f"aux_grad_calibration.shared_scale={s}", f"+run_id=SCR_{arm}_s{seed}_x{s:g}", *COMMON]


def result(arm, seed, s):
    p = OUT / f"SCR_{arm}_s{seed}_x{s:g}.json"
    return json.loads(p.read_text()) if p.exists() else None


def gpu_hours():
    return sum(json.loads(p.read_text())["wall_seconds"] for p in OUT.glob("SCR_*.json")) / 3600


def check(r, tag):
    v = r["val"]
    bad = [k for k in ("top1", "sl", "ap") if not (isinstance(v.get(k), float) and math.isfinite(v[k]))]
    h = r["history"]
    if bad or any(not math.isfinite(x["loss"]) for x in h):
        return f"{tag}: NaN/inf ({bad or 'loss'})"
    if h[-1]["ce"] > h[0]["ce"] or v["top1"] < 0.5:
        return f"{tag}: diverged (ce {h[0]['ce']:.3f} -> {h[-1]['ce']:.3f}, top1 {v['top1']:.3f})"
    return None                                   # ADR-027: calibrated presence BCE is reported, not a stop rule


def train(arm, seed, s):
    tag = f"{arm} seed {seed} s={s:g}"
    r = result(arm, seed, s)
    if r is None:
        if gpu_hours() > GPU_H_CAP:
            log(f"STOP: cumulative GPU {gpu_hours():.1f} h > {GPU_H_CAP} h before {tag}"); sys.exit(3)
        log(f"start {tag}")
        rc = subprocess.call([sys.executable, str(ROOT / "scripts/train.py"), *overrides(arm, seed, s)])
        if rc != 0:
            log(f"STOP: {tag} exited {rc} (re-run this script to resume it)"); sys.exit(2)
        r = result(arm, seed, s)
    problem = check(r, tag)
    v = r["val"]
    log(f"done {tag}: top1 {v['top1']:.4f} SL {v['sl']:.4f} AP {v['ap']:.4f} FPR95 {v['fpr95_val']:.4f} "
        f"presBCE {v.get('presence_bce', float('nan')):.3f} (base {v.get('presence_bce_base_rate', float('nan')):.3f}) "
        f"GPU total {gpu_hours():.1f} h")
    if problem:
        log(f"STOP: {problem}"); sys.exit(4)
    return r


def select():
    ref = result("a", 0, 1.0)["val"]["top1"]
    sel = {"rule": "top1 >= a(s=1,seed0) - 0.005, then max val AP, ties -> s closest to 1", "a_top1_ref": ref, "arms": {}}
    for arm in ARMS:
        cand = []
        for s in SCALES:
            v = result(arm, 0, s)["val"]
            cand.append({"s": s, "top1": v["top1"], "ap": v["ap"], "sl": v["sl"], "eligible": v["top1"] >= ref - 0.005})
        ok = [c for c in cand if c["eligible"]] or cand
        best = max(ok, key=lambda c: (round(c["ap"], 6), -abs(math.log(c["s"]))))
        sel["arms"][arm] = {"chosen_s": best["s"], "candidates": cand, "fallback_no_eligible": not any(c["eligible"] for c in cand)}
    p = ROOT / "results/screening/selection.json"; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sel, indent=1))
    log("selection: " + ", ".join(f"{a}={v['chosen_s']:g}" for a, v in sel["arms"].items()))
    return sel


def main():
    (ROOT / "results/screening").mkdir(parents=True, exist_ok=True)
    log(f"phase 1 sanity (GPU so far {gpu_hours():.1f} h)")
    for arm in ("a", "b"):
        train(arm, 0, 1.0)
    a, b = result("a", 0, 1.0)["val"], result("b", 0, 1.0)["val"]
    sanity = {"presence_bce_calibrated": {"a": a["presence_bce"], "b": b["presence_bce"]},
              "presence_bce_base_rate": a["presence_bce_base_rate"],
              "b_minus_a": {"AP": b["ap"] - a["ap"], "SL": b["sl"] - a["sl"], "FPR95": b["fpr95_val"] - a["fpr95_val"],
                            "top1": b["top1"] - a["top1"]}}
    (ROOT / "results/screening/sanity.json").write_text(json.dumps(sanity, indent=1))
    log(f"SANITY {json.dumps(sanity)}")
    log("phase 2 search")
    for s in SCALES:
        for arm in ARMS:
            train(arm, 0, s)
    sel = select()
    log("phase 3 final seeds")
    for seed in SEEDS_FINAL:
        for arm in ARMS:
            train(arm, seed, sel["arms"][arm]["chosen_s"])
    log(f"ALL DONE, GPU total {gpu_hours():.1f} h")


if __name__ == "__main__":
    main()
