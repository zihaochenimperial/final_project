#!/usr/bin/env python
"""Fairness check (EXPERIMENT_PLAN §6.3). Two modes:

  config mode: python scripts/fairness_check.py conf/arm/a.yaml conf/arm/b.yaml [...]
      every arm file must be a plain dict of allowed arm fields (no `defaults`, no
      package overrides), so an arm cannot touch data/model/train/search settings.
  run mode:    python scripts/fairness_check.py --runs runA.json runB.json
      compares run summaries (written by train.py) on the fields that must match.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

ALLOWED_ARM_KEYS = {
    "name", "concept_layer", "readout", "region", "presence", "boundary", "snr", "cfar",
    "flux", "annulus", "annulus_only", "sdf", "ppc", "test_threshold",
    "region_erode_px", "annulus_neg", "leakage_energy",          # PLAN_v3 arms (TASK-108)
    "presence_mean",                                             # matched-budget control (ADR-017)
}
MUST_MATCH = ["split_hash", "n_params", "train_steps", "n_search_trials", "epochs", "batch_size",
              "backbone", "eval_version", "seed_list"]
AUX_RATIO_TOL = 0.05
POS_PIXEL_TOL = 0.01


def check_configs(paths):
    rows, ok = [], True
    for p in paths:
        txt = Path(p).read_text()
        d = yaml.safe_load(txt) or {}
        problems = []
        if "@package" in txt:
            problems.append("package override")
        if "defaults" in d:
            problems.append("defaults list")
        extra = set(d) - ALLOWED_ARM_KEYS
        if extra:
            problems.append(f"non-arm keys {sorted(extra)}")
        if d.get("name") != Path(p).stem:
            problems.append("name != file stem")
        rows.append((p, "PASS" if not problems else "FAIL", "; ".join(problems)))
        ok &= not problems
    return ok, rows


def check_runs(paths):
    runs = [json.loads(Path(p).read_text()) for p in paths]
    ref = runs[0]
    rows, ok = [], True
    for k in MUST_MATCH:
        vals = [r.get(k) for r in runs]
        good = all(v == vals[0] for v in vals) and vals[0] is not None
        rows.append((k, "PASS" if good else "FAIL", str(vals)))
        ok &= good
    ratios = [r.get("aux_grad_ratio") for r in runs if r.get("aux_grad_ratio") is not None]
    if ratios:
        good = all(abs(x - 0.30) <= AUX_RATIO_TOL for x in ratios)
        rows.append(("aux_grad_ratio≈0.30", "PASS" if good else "FAIL", str(ratios)))
        ok &= good
    pos = {r["arm"]: r["boundary_pos_pixels"] for r in runs if r.get("boundary_pos_pixels")}
    if "b" in pos and "c" in pos:
        rel = abs(pos["b"] - pos["c"]) / pos["b"]
        good = rel <= POS_PIXEL_TOL
        rows.append(("B/C positive pixels", "PASS" if good else "FAIL", f"rel diff {rel:.4f}"))
        ok &= good
    del ref
    return ok, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--runs", action="store_true")
    a = ap.parse_args()
    ok, rows = (check_runs if a.runs else check_configs)(a.paths)
    print("| item | result | detail |\n|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} |")
    print("FAIRNESS PASS" if ok else "FAIRNESS FAIL")
    sys.exit(0 if ok else 1)
