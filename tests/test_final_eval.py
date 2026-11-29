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
                                         **({"sl": 0.2, "eim": 0.7} if pres else {})}}})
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
