"""Resume-from-breakpoint (default for every run) and TensorBoard logging.

* engine: a run killed after epoch 1 and restarted ends bit-identical (CPU, num_workers=0) to an
  uninterrupted run, including WARDEN's CFAR queue / SNR EMA buffers; a finished run is skipped.
* search: an interrupted study continues to trials_per_arm complete trials; a trial killed while
  RUNNING is retried with the same params (so its inner run id, hence its epoch state, is reused).
"""
import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("WARDEN_DATA_ROOT", ROOT / "data/raw/rival10"))
needs_data = pytest.mark.skipif(not (DATA / "meta").exists(), reason="RIVAL10 not downloaded")


def _cfg(tmp_path, run_id, extra=()):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(str(ROOT / "conf"), version_base="1.3"):
        cfg = OmegaConf.to_container(compose("config", overrides=[
            "arm=warden", "model=r18", "model.pretrained=false", "data.limit_train=16", "data.limit_val=16",
            "train.batch_size=8", "train.epochs=2", "data.num_workers=0", "save_checkpoint=false",
            "device=cpu", "verify_data=split_only", *extra]), resolve=True)
    cfg.update(run_id=run_id, results_dir=str(tmp_path / "runs"), resume_dir=str(tmp_path / "resume"),
               tb_dir=str(tmp_path / "tb"))
    return cfg


@needs_data
def test_resume_is_identical_to_uninterrupted(tmp_path):
    from warden.engine import run

    full = run(_cfg(tmp_path, "full"))
    assert full["train_steps"] == 4 and full["resumed_at_steps"] == []
    assert [e["epoch"] for e in full["epoch_log"]] == [1]          # epoch 2 ends the run (no state needed)

    cut = _cfg(tmp_path, "cut"); cut["_stop_after_epochs"] = 1
    r = run(cut)
    assert r == {"interrupted": True, "epoch": 1, "step": 2}
    assert (tmp_path / "resume/cut/state.pt").exists()
    res = run(_cfg(tmp_path, "cut"))
    assert res["resumed_at_steps"] == [2] and res["train_steps"] == 4
    assert not (tmp_path / "resume/cut/state.pt").exists()          # cleaned up once finished

    assert [h["loss"] for h in res["history"]] == pytest.approx([h["loss"] for h in full["history"]], abs=1e-6)
    for k in ("top1", "sl", "ap", "fpr95_val"):
        assert res["val"][k] == pytest.approx(full["val"][k], abs=1e-6, nan_ok=True)
    assert res["lambdas"] == full["lambdas"]

    again = run(_cfg(tmp_path, "full"))                             # finished -> skipped, same summary
    assert again == json.loads((tmp_path / "runs/full.json").read_text())

    assert any((tmp_path / "tb/full").iterdir())                    # TensorBoard event file written


@needs_data
def test_resume_refuses_other_config(tmp_path):
    from warden.engine import run

    cut = _cfg(tmp_path, "x"); cut["_stop_after_epochs"] = 1
    run(cut)
    with pytest.raises(RuntimeError, match="different config"):
        run(_cfg(tmp_path, "x", extra=["train.lr_head=0.02"]))


def _search_module():
    spec = importlib.util.spec_from_file_location("search", ROOT / "scripts/search.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_search_resumes(tmp_path, monkeypatch):
    import optuna

    m = _search_module()
    monkeypatch.setattr(m, "ROOT", tmp_path)                        # outputs go to tmp
    (tmp_path / "conf").symlink_to(ROOT / "conf")
    n = __import__("yaml").safe_load((ROOT / "conf/search.yaml").read_text())["trials_per_arm"]
    calls = []

    def fake(cfg, crash_at=None):
        calls.append(cfg["run_id"])
        if crash_at and len(calls) == crash_at:
            raise RuntimeError("simulated crash")
        return {"val": {"top1": 0.9, "ap": cfg["train"]["lr_head"], "sl": 0.5}}

    args = ["--storage_dir", str(tmp_path / "db"), "arm=a", "model=r18"]
    with pytest.raises(RuntimeError):
        m.main(args, run_fn=lambda c: fake(c, crash_at=5))
    # a second process was hard-killed mid-trial: leaves a RUNNING trial with params
    study = optuna.load_study(study_name="a_resnet18", storage=f"sqlite:///{tmp_path / 'db'}/a_resnet18.db")
    t = study.ask()
    for k, lo, hi in (("shared_aux_scale", 0.25, 4.0), ("lr_head", 3e-3, 3e-2), ("weight_decay", 1e-5, 1e-3)):
        t.suggest_float(k, lo, hi, log=True)
    stale_params = dict(t.params)

    calls.clear()
    out = m.main(args, run_fn=fake)
    res = json.loads(out.read_text())
    assert len(res["trials"]) == n and res["n_resumed_trials"] == 1
    assert len(calls) == n - 4                                       # only the missing trials ran
    assert any(tr["params"] == stale_params for tr in res["trials"])  # stale trial retried with same params

    calls.clear()
    m.main(args, run_fn=fake)                                        # already complete -> nothing runs
    assert calls == []


def test_epoch_data_depends_only_on_seed_and_epoch():
    """Pilot audit (D0_fairness): with persistent workers a resumed run saw a different sample order.
    Now each epoch's order + worker seeds come from a generator re-seeded with (seed, epoch)."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from warden.engine import epoch_seed

    ds = TensorDataset(torch.arange(64))

    def epoch_batches(dl, seed, epoch):
        dl.generator.manual_seed(epoch_seed(seed, epoch))
        return [b[0].tolist() for b in dl]

    kw = dict(batch_size=8, shuffle=True, drop_last=True, num_workers=2, persistent_workers=False)
    dl = DataLoader(ds, generator=torch.Generator(), **kw)
    uninterrupted = [epoch_batches(dl, 0, e) for e in range(3)]
    fresh = DataLoader(ds, generator=torch.Generator(), **kw)                 # resumed process, new loader
    torch.manual_seed(12345)                                                   # global RNG state irrelevant
    assert epoch_batches(fresh, 0, 2) == uninterrupted[2]
    assert uninterrupted[1] != uninterrupted[2]                                # epochs still reshuffle
    assert epoch_batches(fresh, 1, 2) != uninterrupted[2]                      # seeds differ
