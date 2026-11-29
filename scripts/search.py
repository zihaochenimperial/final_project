#!/usr/bin/env python
"""Per-arm Optuna TPE search (conf/search.yaml): 16 trials, selected on val only.

  python scripts/search.py arm=warden model=r18
Objective = val AP - val SL, constraint top1 >= arm A top1 - 0.5pp (pass --a_top1 from A's search).
Writes results/search/<arm>_<backbone>.json with all trials and the chosen params.
"""
import argparse
import json
import sys
from pathlib import Path

import optuna
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warden.engine import run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a_top1", type=float, default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    sc = yaml.safe_load((ROOT / "conf/search.yaml").read_text())
    with initialize_config_dir(str(ROOT / "conf"), version_base="1.3"):
        base = OmegaConf.to_container(compose("config", overrides=a.overrides), resolve=True)

    def objective(trial):
        cfg = json.loads(json.dumps(base))
        cfg["aux_grad_calibration"]["shared_scale"] = trial.suggest_float("shared_aux_scale", 0.25, 4.0, log=True)
        cfg["train"]["lr_head"] = trial.suggest_float("lr_head", 3e-3, 3e-2, log=True)
        cfg["train"]["weight_decay"] = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
        cfg["n_search_trials"] = sc["trials_per_arm"]
        cfg["save_checkpoint"] = False
        cfg["results_dir"] = "results/search/trials"
        cfg["run_id"] = f"search_{cfg['arm']['name']}_{cfg['model']['name']}_t{trial.number}"
        v = run(cfg)["val"]
        trial.set_user_attr("val", {k: v[k] for k in ("top1", "ap", "sl") if k in v})
        if a.a_top1 is not None and v["top1"] < a.a_top1 - 0.005:
            return float("-inf")
        return v.get("ap", 0.0) - v["sl"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=sc["trials_per_arm"])
    out = ROOT / "results/search" / f"{base['arm']['name']}_{base['model']['name']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"best_params": study.best_params, "best_value": study.best_value,
                               "trials": [{"params": t.params, "value": t.value, **t.user_attrs} for t in study.trials]},
                              indent=1))
    print(out, study.best_params)
