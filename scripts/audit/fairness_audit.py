#!/usr/bin/env python
"""TASK-104: fairness and reproducibility audit of the pilot (PLAN_v3 R8, R12). Read-only.

1. config diff between the three arms (from the resolved config stored in each checkpoint)
2. tuning count, parameter count, auxiliary-gradient calibration, learning-curve endpoints (pilot run JSONs)
3. same seed -> same initial weights and same first batches across arms? (replays engine.run's set-up prefix)
4. resume: what the saved state contains; does a resumed run see the same sample order as an uninterrupted one
   with the pilot's DataLoader settings (persistent workers)? (small synthetic replay)
5. provenance: how many RIVAL10 images are ImageNet-1k *train* images (seen by the ImageNet-pretrained backbone)
Writes results/audit/D0_fairness.json.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, RUN_IDS, data_root, pilot_summary  # noqa: E402

from warden import engine  # noqa: E402
from warden.data.dataset import load_same_class_groups  # noqa: E402
from warden.data.splits import load_splits  # noqa: E402
from warden.losses import build_losses  # noqa: E402
from warden.models import build_model  # noqa: E402

IGNORE = {"run_id", "results_dir"}


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def cfg_of(arm, seed):
    return torch.load(ROOT / "checkpoints" / f"{RUN_IDS[arm, seed]}.pt", map_location="cpu", weights_only=False)["cfg"]


def config_diff():
    res = {}
    for seed in (0, 1):
        base = flat(cfg_of("a", seed))
        for arm in ("b", "warden"):
            other = flat(cfg_of(arm, seed))
            keys = set(base) | set(other)
            diff = sorted(k for k in keys if base.get(k) != other.get(k) and k not in IGNORE)
            res[f"a_vs_{arm}_seed{seed}"] = {"non_arm_diffs": [k for k in diff if not k.startswith("arm.")],
                                            "arm_diffs": [k for k in diff if k.startswith("arm.")]}
    return res


def run_facts():
    out = {}
    for (arm, s) in RUN_IDS:
        j = pilot_summary(arm, s)
        h = j["history"]
        out[f"{arm}{s}"] = {"n_search_trials": j["n_search_trials"], "n_params": j["n_params"], "train_steps": j["train_steps"],
                            "epochs": j["epochs"], "batch_size": j["batch_size"], "lambdas": j["lambdas"],
                            "aux_grad_ratio_per_term": j["aux_grad_ratio_per_term"], "resumed_at_steps": j["resumed_at_steps"],
                            "ce_first": h[0]["ce"], "ce_last": h[-1]["ce"], "loss_last": h[-1]["loss"],
                            "split_hash": j["split_hash"], "eval_version": j["eval_version"], "git_sha": j["git_sha"],
                            "boundary_pos_pixels": j.get("boundary_pos_pixels")}
    return out


def _h(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def same_seed_prefix(seed=0, n_batches=3):
    """Replay engine.run up to the first batches (same calls, same order) for each arm and hash what comes out."""
    res = {}
    for arm in ("a", "b", "warden"):
        cfg = cfg_of(arm, seed)
        cfg["data"]["root"] = data_root()
        engine.seed_all(cfg["seed"])
        splits = load_splits(str(ROOT / cfg["split_file"]))
        parts = list(cfg["data"]["parts"])
        groups = load_same_class_groups(ROOT / cfg["data"]["same_class_groups"])
        tl, _ = engine.make_loaders(cfg, splits, parts, groups)
        model = build_model(cfg["model"], cfg["arm"], len(parts), cfg["concept"])
        build_losses(cfg["arm"], len(parts))
        init_hash = hashlib.sha256(b"".join(v.cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()[:16]
        hs = []
        for i, b in enumerate(tl):
            hs.append({"image": _h(b["image"]), "mask": _h(b["mask224"].to(torch.uint8)), "label": _h(b["label"])})
            if i + 1 == n_batches:
                break
        del tl
        res[arm] = {"init_weights": init_hash, "first_batches": hs}
    same_init = len({r["init_weights"] for r in res.values()}) == 1
    same_data = all(res[a]["first_batches"] == res["a"]["first_batches"] for a in res)
    return {"per_arm": res, "same_init_across_arms": same_init, "same_first_batches_across_arms": same_data}


def resume_order_replay():
    """Pilot DataLoader settings (shuffle, persistent workers) on a toy index dataset: does restoring the RNG at an
    epoch boundary and building a fresh loader reproduce the next epoch's order of an uninterrupted loader?"""
    ds = torch.utils.data.TensorDataset(torch.arange(64))
    kw = dict(batch_size=8, shuffle=True, drop_last=True, num_workers=2, persistent_workers=True)
    engine.seed_all(0)
    dl = torch.utils.data.DataLoader(ds, **kw)
    _ = [b[0].tolist() for b in dl]                         # epoch 1
    state = torch.get_rng_state()
    uninterrupted = [b[0].tolist() for b in dl][:2]          # epoch 2, same (persistent) loader
    torch.set_rng_state(state)
    fresh = torch.utils.data.DataLoader(ds, **kw)            # what a resumed run does
    resumed = [b[0].tolist() for b in fresh][:2]
    return {"uninterrupted_epoch2_first_batches": uninterrupted, "resumed_epoch2_first_batches": resumed,
            "identical": uninterrupted == resumed}


def resume_state_contents():
    src = (ROOT / "src/warden/engine.py").read_text()
    keys = re.findall(r'"(\w+)": ', src[src.index("_save_state(state_path, {"): src.index("_save_state(state_path, {") + 900])
    return {"saved_keys": sorted(set(keys)),
            "covers": {k: k in keys for k in ("model", "opt", "sched", "scaler", "losses", "rng", "step", "epoch")},
            "rng_contents": "python random, numpy, torch CPU, torch CUDA (engine._get_rng)",
            "dataloader_sampler_and_workers": "not saved: a resumed run builds a new DataLoader (see resume_order_replay)"}


def provenance():
    splits = load_splits(str(ROOT / "splits/rival10_v1.json"))
    pat_tr = re.compile(r"^n\d{8}_n\d{8}_\d+$")
    out = {}
    for name in ("train", "val", "calib"):
        ids = splits[name]
        n_tr = sum(bool(pat_tr.match(i)) for i in ids)
        n_val = sum("ILSVRC2012_val" in i for i in ids)
        out[name] = {"n": len(ids), "imagenet_train_named": n_tr, "imagenet_val_named": n_val,
                     "share_seen_in_imagenet_pretraining": n_tr / len(ids)}
    return out


def main():
    res = {"config_diff": config_diff(), "run_facts": run_facts(), "same_seed_prefix": same_seed_prefix(),
           "resume_order_replay": resume_order_replay(), "resume_state": resume_state_contents(),
           "provenance": provenance()}
    (ROOT / "results/audit/D0_fairness.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("config_diff", "resume_order_replay", "resume_state", "provenance")}, indent=1, default=str))
    print("same init:", res["same_seed_prefix"]["same_init_across_arms"], "same first batches:",
          res["same_seed_prefix"]["same_first_batches_across_arms"])


if __name__ == "__main__":
    main()
