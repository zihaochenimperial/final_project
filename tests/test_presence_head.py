"""ADR-024: presence head = exp(t_p) * LSE_p + b_p; concept map unchanged; pilot checkpoints still load."""
import math
from pathlib import Path

import pytest
import torch

from warden.models import build_model

ROOT = Path(__file__).resolve().parents[1]
MODEL = {"timm_name": "resnet18.a1_in1k", "pretrained": False, "output_stride": 16}
ARM = {"concept_layer": True}


def _pair(prior=(0.1, 0.5, 0.9)):
    torch.manual_seed(0)
    old = build_model(MODEL, ARM, 3, {"channels": 64, "filters_per_part": 4}).eval()
    torch.manual_seed(0)
    new = build_model(MODEL, ARM, 3, {"channels": 64, "filters_per_part": 4, "presence_head": "affine",
                                      "presence_prior": list(prior)}).eval()
    return old, new


def test_affine_head_changes_only_presence_and_starts_at_log_odds():
    old, new = _pair()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        a, b = old(x), new(x)
    assert torch.allclose(a["Zbar"], b["Zbar"]) and torch.allclose(a["logits"], b["logits"])
    off = b["presence"] - a["presence"]                       # temperature 1 at init -> pure offset
    expect = torch.tensor([math.log(p / (1 - p)) for p in (0.1, 0.5, 0.9)])
    assert torch.allclose(off, expect.expand_as(off), atol=1e-5)
    assert sum(p.numel() for p in new.parameters()) - sum(p.numel() for p in old.parameters()) == 6


def test_affine_params_are_trained_with_the_head_lr():
    _, new = _pair()
    names = {id(p) for p in new.param_groups(1e-3, 1e-2)[1]["params"]}
    assert id(new.presence_bias) in names and id(new.presence_logtemp) in names


def test_pilot_checkpoint_still_loads_with_default_head():
    ck = ROOT / "checkpoints/PILOT5_a_r18_s0.pt"
    if not ck.exists():
        pytest.skip("pilot checkpoint not on this machine")
    d = torch.load(ck, map_location="cpu", weights_only=False)
    m = build_model(d["cfg"]["model"], d["cfg"]["arm"], len(d["cfg"]["data"]["parts"]), d["cfg"]["concept"])
    m.load_state_dict(d["model"])                              # strict: no new keys for the pilot head
    assert m.presence_head == "lse"


def test_bias_head_is_a_pure_offset_with_full_gradient():
    torch.manual_seed(0)
    old = build_model(MODEL, ARM, 3, {"channels": 64, "filters_per_part": 4}).eval()
    torch.manual_seed(0)
    new = build_model(MODEL, ARM, 3, {"channels": 64, "filters_per_part": 4, "presence_head": "bias",
                                      "presence_prior": [0.2, 0.2, 0.2]}).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        a, b = old(x), new(x)
    assert torch.allclose(b["presence"] - a["presence"], torch.full_like(a["presence"], math.log(0.25)), atol=1e-5)
    assert not hasattr(new, "presence_logtemp")
    assert sum(p.numel() for p in new.parameters()) - sum(p.numel() for p in old.parameters()) == 3


def test_calibrator_is_stop_gradient_and_leaves_the_pilot_head_unchanged():
    torch.manual_seed(0)
    old = build_model(MODEL, ARM, 3, {"channels": 64, "filters_per_part": 4})
    torch.manual_seed(0)
    new = build_model(MODEL, ARM, 3, {"channels": 64, "filters_per_part": 4, "presence_calibrator": True,
                                      "presence_prior": [0.2, 0.3, 0.1]})
    old.eval(); new.eval()
    x = torch.randn(2, 3, 224, 224)
    a, b = old(x), new(x)
    for k in ("Zbar", "presence", "logits"):
        assert torch.allclose(a[k], b[k])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(b["presence_cal"], torch.ones_like(b["presence_cal"]))
    loss.backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for n, p in new.named_parameters() if not n.startswith("cal_"))
    assert new.cal_bias.grad is not None and new.cal_logtemp.grad is not None
    assert sum(p.numel() for p in new.parameters()) - sum(p.numel() for p in old.parameters()) == 6
