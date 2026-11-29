"""TASK-010: summarize() on synthetic per-image records (never the real test split)."""
import numpy as np
import pytest
import yaml
from pathlib import Path

from warden.final import summarize

ROOT = Path(__file__).resolve().parents[1]
PROTO = yaml.safe_load((ROOT / "conf/eval/protocol_v1.yaml").read_text())
rng = np.random.default_rng(0)


def fake(n, p_present=0.5, shift=2.0, prefix="x"):
    recs = []
    for i in range(n):
        pres = int(rng.random() < p_present)
        z = rng.normal() + shift * pres
        recs.append({"id": f"{prefix}{i}", "label": 0, "pred": int(rng.random() < 0.9) * 0 + (0 if rng.random() < 0.9 else 1),
                     "parts": {"wings": {"present": pres, "same_class": 1, "logit": z, "max_z": z,
                                         **({"sl": 0.2, "eim": 0.7, "mppo_hit": {"wings": True}} if pres else {})}}})
    return recs


def test_summary_fields_and_conformal_bound():
    fprs = []
    for rep in range(200):
        val, cal, test = fake(400, prefix=f"v{rep}_"), fake(400, prefix=f"c{rep}_"), fake(1000, prefix=f"t{rep}_")
        s = summarize(val, cal, test, ["wings"], PROTO)
        fprs.append(s["parts"]["wings"]["conformal"]["0.05"]["fpr"])
    assert np.mean(fprs) <= 0.05 + 0.005
    p = s["parts"]["wings"]
    assert 0.5 < p["ap"] <= 1 and 0 <= p["fpr95_same_class"] <= 1
    assert p["sl"] == pytest.approx(0.2) and s["macro_sl"] == pytest.approx(0.2)
    assert s["eval_version"].startswith("eval-v1")
    assert p["mppo_kstar"] == "wings" and p["mppo"] == pytest.approx(1.0)


def test_too_few_calib_nulls_is_skipped_not_faked():
    val, test = fake(200), fake(200)
    cal = [r for r in fake(100) if r["parts"]["wings"]["present"]][:50] + \
          [r for r in fake(100) if not r["parts"]["wings"]["present"]][:10]
    s = summarize(val, cal, test, ["wings"], PROTO)
    assert "skipped" in s["parts"]["wings"]["conformal"]["0.01"]
    assert "skipped" in s["parts"]["wings"]["conformal"]["0.05"]   # 10 < 19
    assert "tau" in s["parts"]["wings"]["conformal"]["0.1"]         # 10 >= 9


def test_mondrian_groups():
    val, cal, test = fake(300), fake(600), fake(600)
    classes = {r["id"]: ("a" if i % 2 else "b") for rs in (val, cal, test) for i, r in enumerate(rs)}
    s = summarize(val, cal, test, ["wings"], PROTO, classes_of=classes)
    c = s["parts"]["wings"]["conformal"]["0.05"]
    assert set(c["mondrian_groups"]) == {"a", "b"} and 0 <= c["mondrian_fpr"] <= 1


def test_p0_collect_on_val_split_smoke():
    """collect_p0 + summarize_localization on a few VAL images (real data if present, never test)."""
    import os
    data = Path(os.environ.get("WARDEN_DATA_ROOT", ROOT / "data/raw/rival10"))
    if not (data / "meta").exists():
        pytest.skip("RIVAL10 not downloaded")
    import torch
    from torch.utils.data import DataLoader, Subset
    from warden.data.dataset import RivalParts, load_same_class_groups
    from warden.data.splits import load_splits
    from warden.engine import _collate
    from warden.final import collect_p0, summarize_localization
    from warden.models import ConceptNet

    splits = load_splits(str(ROOT / "splits/rival10_v1.json"))
    parts = ["wings", "beak"]
    ds = RivalParts(data, splits["val"][:8], splits, parts, load_same_class_groups(ROOT / "results/audit/g0_verdict.json"), train=False)
    model = ConceptNet("resnet18", pretrained=False, concept_layer=False)
    recs = collect_p0(model, DataLoader(ds, batch_size=4, collate_fn=_collate), parts, torch.device("cpu"), PROTO)
    s = summarize_localization(recs, parts)
    assert s["n_test"] == 8 and 0 <= s["top1"] <= 1
