#!/usr/bin/env python
"""Hydra entry point.  Examples:

  python scripts/train.py arm=a model=r18 seed=0
  python scripts/train.py -m arm=p0,a,b,c seed=0,1,2 model=r18 phase=1
  python scripts/train.py arm=a model=r18 verify_data=split_only data.limit_train=64 train.max_steps=4 wandb.mode=disabled  # CPU smoke
"""
import subprocess
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warden.engine import run  # noqa: E402


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    c = OmegaConf.to_container(cfg, resolve=True)
    if c.get("verify_data", "full") == "full":
        rc = subprocess.call([sys.executable, str(ROOT / "scripts/verify_data.py"), "--root", str(c["data"]["root"]),
                              "--expect-split-hash", c["expect_split_hash"]])
        if rc:
            raise SystemExit("verify_data failed: raw data or split changed (or MANIFEST missing)")
    s = run(c)
    print({k: s[k] for k in ("run_id", "train_steps", "wall_seconds")}, s["val"].get("top1"), s["val"].get("ap"), s["val"].get("sl"))
    return s["val"].get("ap", 0.0) - (s["val"].get("sl") or 0.0)


if __name__ == "__main__":
    main()
