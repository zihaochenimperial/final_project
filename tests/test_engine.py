"""End-to-end smoke on real data (skipped when RIVAL10 is not present)."""
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("WARDEN_DATA_ROOT", ROOT / "data/raw/rival10"))
pytestmark = pytest.mark.skipif(not (DATA / "meta").exists(), reason="RIVAL10 not downloaded")


@pytest.mark.parametrize("arm", ["a", "warden"])
def test_smoke_train(arm, tmp_path):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from warden.engine import run

    with initialize_config_dir(str(ROOT / "conf"), version_base="1.3"):
        cfg = OmegaConf.to_container(compose("config", overrides=[
            f"arm={arm}", "model=r18", "model.pretrained=false", "data.limit_train=16", "data.limit_val=16",
            "train.batch_size=8", "train.max_steps=2", "data.num_workers=0", "save_checkpoint=false",
            f"results_dir={tmp_path.relative_to(ROOT) if tmp_path.is_relative_to(ROOT) else 'results/smoke'}"]),
            resolve=True)
    s = run(cfg)
    assert s["train_steps"] == 2 and s["n_params"] > 0
    assert abs(s["aux_grad_ratio"] - 0.30) < 1e-3
    assert 0 <= s["val"]["sl"] <= 1 and "ap" in s["val"]
    json.dumps(s, default=float)
