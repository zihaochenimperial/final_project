#!/usr/bin/env python
"""The ONLY entry point allowed to read the test split. Human-only (agents are denied by permissions).

Every invocation is appended to logs/TEST_ACCESS.log before any test id is touched.
  python scripts/final_eval.py --confirm-test --run-id <id> --arm <arm> [--checkpoint checkpoints/<id>.pt]
Writes results/final/<run_id>.json (FPR@95 thresholds from val, conformal thresholds from calib).
"""
import argparse
import datetime
import getpass
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from _common import git  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-test", action="store_true", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("refusing: working tree has uncommitted changes (test results must map to a commit)")
    line = "\t".join([datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                      git("rev-parse", "HEAD"), a.run_id, a.arm, getpass.getuser()])
    with open(ROOT / "logs/TEST_ACCESS.log", "a") as f:
        f.write(line + "\n")
    os.environ["WARDEN_CONFIRM_TEST"] = "1"
    print(f"logged test access: {line}")

    import torch
    import yaml
    from torch.utils.data import DataLoader

    from warden.data.dataset import RivalParts, load_same_class_groups
    from warden.data.splits import load_splits
    from warden.engine import _collate
    from warden.final import collect, collect_p0, summarize, summarize_localization
    from warden.models import build_model

    ck = torch.load(a.checkpoint or ROOT / "checkpoints" / f"{a.run_id}.pt", map_location="cpu")
    cfg = ck["cfg"]
    if cfg["arm"]["name"] != a.arm:
        sys.exit(f"checkpoint arm {cfg['arm']['name']} != --arm {a.arm}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts = list(cfg["data"]["parts"])
    model = build_model(cfg["model"], cfg["arm"], len(parts), cfg["concept"]).to(dev)
    model.load_state_dict(ck["model"])
    splits = load_splits(str(ROOT / cfg["split_file"]))
    groups = load_same_class_groups(ROOT / cfg["data"]["same_class_groups"])
    protocol = yaml.safe_load((ROOT / cfg["eval_protocol"]).read_text())

    def loader(split):
        ds = RivalParts(cfg["data"]["root"], splits[split], splits, parts, groups, train=False)
        return DataLoader(ds, batch_size=a.batch, num_workers=4, collate_fn=_collate)

    if model.concept is None:                 # P0: Grad-CAM localisation + top-1 only
        res = summarize_localization(collect_p0(model, loader("test"), parts, dev, protocol), parts)
    else:
        val = collect(model, loader("val"), parts, dev, protocol, localization=False)
        calib = collect(model, loader("calib"), parts, dev, protocol, localization=False)
        test = collect(model, loader("test"), parts, dev, protocol, localization=True)
        import csv
        classes_of = {r["id"]: r["class"] for r in csv.DictReader(open(ROOT / "data/index/rival10_index.csv"))}
        res = summarize(val, calib, test, parts, protocol, classes_of=classes_of)
    res.update(run_id=a.run_id, arm=a.arm, git_sha=git("rev-parse", "HEAD"), access_log_line=line)
    out = ROOT / "results/final" / f"{a.run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {out}")
