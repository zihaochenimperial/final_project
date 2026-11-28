import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args):
    return subprocess.run([PY, *args], cwd=ROOT, capture_output=True, text=True)


def test_all_arms_fair():
    arms = sorted(str(p) for p in (ROOT / "conf/arm").glob("*.yaml"))
    assert run("scripts/fairness_check.py", *arms).returncode == 0


def test_bad_arm_fails(tmp_path):
    bad = tmp_path / "x.yaml"
    bad.write_text("name: x\ntrain: {epochs: 60}\n")
    assert run("scripts/fairness_check.py", str(bad)).returncode == 1


def test_run_mode(tmp_path):
    base = {"split_hash": "h", "n_params": 1, "train_steps": 2, "n_search_trials": 16, "epochs": 30,
            "batch_size": 64, "backbone": "r50", "eval_version": "eval-v1.0", "seed_list": [0],
            "aux_grad_ratio": 0.3}
    a = tmp_path / "b.json"; b = tmp_path / "c.json"
    a.write_text(json.dumps({**base, "arm": "b", "boundary_pos_pixels": 1000}))
    b.write_text(json.dumps({**base, "arm": "c", "boundary_pos_pixels": 1005}))
    assert run("scripts/fairness_check.py", "--runs", str(a), str(b)).returncode == 0
    b.write_text(json.dumps({**base, "arm": "c", "boundary_pos_pixels": 1100}))
    assert run("scripts/fairness_check.py", "--runs", str(a), str(b)).returncode == 1


def test_eval_manifest_current():
    r = run("scripts/manifest.py", "eval", "--check")
    assert r.returncode == 0, r.stdout


def test_seeds_and_search_frozen_values():
    import yaml
    assert yaml.safe_load((ROOT / "conf/seeds.yaml").read_text())["seeds"] == list(range(10))
    assert yaml.safe_load((ROOT / "conf/search.yaml").read_text())["trials_per_arm"] == 16
