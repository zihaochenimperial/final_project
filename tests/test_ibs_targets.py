"""TASK-108: inward-shift family targets and losses (PLAN_v3 §4.2-4.3)."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from warden.data.regions import (annulus, contour_band, eroded_mask, inward_band, misplaced_contour,
                                 signed_distance)
from warden.losses import build_losses
from warden.losses.ibs import AnnulusNegBCE, LeakageEnergy

ROOT = Path(__file__).resolve().parents[1]
S = 224
yy, xx = np.mgrid[0:S, 0:S]
DISK = (xx - 112) ** 2 + (yy - 112) ** 2 < 40 ** 2


def strip(width):
    return (yy >= 112 - width // 2) & (yy < 112 - width // 2 + width) & (xx > 20) & (xx < 204)


@pytest.mark.parametrize("d", [0, 2, 4, 8])
@pytest.mark.parametrize("shape", ["disk", "strip"])
def test_inward_band_location(d, shape):
    m = DISK if shape == "disk" else strip(30)
    phi = signed_distance(m)
    t = inward_band(m, d, 2.0, phi)
    assert t.any() and not (t & ~m).any()                         # inside the part only
    assert phi[t].min() >= -d - 1 - 1e-9 and phi[t].max() <= min(-d + 1, -1) + 1e-9


def test_d0_is_the_inner_half_of_the_part_boundary_target():
    phi = signed_distance(DISK)
    b = contour_band(DISK, 2.0, phi)
    i0 = inward_band(DISK, 0, 2.0, phi)
    assert np.array_equal(i0, b & DISK)                             # IBS(0) = arm b's ring minus its outside half
    assert set(np.unique(phi[i0])) == {-1.0}


def test_thin_part_band_empties_for_large_shift():
    thin = strip(6)
    assert inward_band(thin, 0, 2.0).any()
    assert not inward_band(thin, 8, 2.0).any()


def test_misplaced_contour_preserves_count_and_moves_16px():
    b = contour_band(DISK, 2.0)
    c = misplaced_contour(b, 16, "img:part")
    assert c.sum() == b.sum()                                       # disk far from the border: exact
    cy, cx = np.argwhere(b).mean(0); dy, dx = np.argwhere(c).mean(0)
    assert abs(np.hypot(cy - dy, cx - dx) - 16) < 1e-6
    assert np.array_equal(c, misplaced_contour(b, 16, "img:part"))  # deterministic per key
    edge = contour_band((xx - 14) ** 2 + (yy - 112) ** 2 < 10 ** 2, 2.0)
    ce = misplaced_contour(edge, 16, "x")                           # near the border: best direction keeps all
    assert ce.sum() == edge.sum()


def test_eroded_mask():
    assert np.array_equal(eroded_mask(DISK, 0), DISK)
    e = eroded_mask(DISK, 4)
    assert e.sum() < DISK.sum() and not (e & ~DISK).any()


def _batch(resp_inside=1.0, resp_ring=0.0):
    m = torch.from_numpy(DISK)
    ring = torch.from_numpy(annulus(DISK, 16, 16))
    z = torch.full((1, 1, S, S), -10.0)
    z[0, 0][m] = resp_inside
    z[0, 0][ring] = resp_ring
    Z14 = torch.nn.functional.adaptive_avg_pool2d(z, 14).requires_grad_(True)
    return {"Zbar": Z14}, {"present": torch.ones(1, 1), "mask224": m[None, None], "ring224": ring[None, None]}


def test_leakage_energy_and_annulus_negative():
    out, batch = _batch(5.0, -10.0)
    le = LeakageEnergy()(out, batch)
    assert 0 <= float(le) < 0.2
    le.backward()
    assert torch.isfinite(out["Zbar"].grad).all()
    out2, batch2 = _batch(5.0, 5.0)
    assert float(LeakageEnergy()(out2, batch2)) > float(le)          # more ring response -> more leakage
    assert float(AnnulusNegBCE()(out2, batch2)) > float(AnnulusNegBCE()(out, batch))
    absent = dict(batch2); absent["present"] = torch.zeros(1, 1)
    assert float(LeakageEnergy()(out2, absent)) == 0.0                # absent pairs: no term


def test_build_losses_for_new_arms():
    import yaml
    for name, expect in [("ibs_shift", {"region", "presence", "boundary"}),
                         ("ibs_neg", {"region", "presence", "boundary", "annulus_neg"}),
                         ("ibs_le", {"region", "presence", "boundary", "leakage_energy"}),
                         ("ibs_full", {"region", "presence", "boundary", "annulus_neg", "leakage_energy"}),
                         ("erode", {"region", "presence"}), ("c_prime", {"region", "presence", "boundary"})]:
        arm = yaml.safe_load((ROOT / f"conf/arm/{name}.yaml").read_text())
        assert set(build_losses(arm, 9)) == expect, name


DATA = Path(os.environ.get("WARDEN_DATA_ROOT", ROOT / "data/raw/rival10"))


@pytest.mark.skipif(not (DATA / "meta").exists(), reason="RIVAL10 not downloaded")
def test_dataset_items_existing_arms_unchanged_and_counts_matched():
    from warden.data.dataset import RivalParts, load_same_class_groups
    from warden.data.splits import load_splits
    splits = load_splits(str(ROOT / "splits/rival10_v1.json"))
    groups = load_same_class_groups(ROOT / "results/audit/g0_verdict.json")
    parts = ["long-snout", "wings", "wheels", "text", "horns", "ears", "colored-eyes", "tail", "mane"]
    ids = splits["val"][:40]
    base = RivalParts(str(DATA), ids, splits, parts, groups, train=False)
    cp = RivalParts(str(DATA), ids, splits, parts, groups, train=False, misplace_px=16)
    ib = RivalParts(str(DATA), ids, splits, parts, groups, train=False, band_shift_px=4.0, erode_px=4.0, ring_px=(16, 16))
    nb = nc = 0
    for k in range(len(ids)):
        a, c, i = base[k], cp[k], ib[k]
        assert "frac_region" not in a and "ring224" not in a           # default items carry no new keys
        for pi in range(len(parts)):
            m = a["mask224"][pi].numpy()
            if m.any():
                assert np.array_equal(a["contour"][pi].numpy(), contour_band(m, 2.0))
                assert not (i["contour"][pi].numpy() & ~m).any()
        nb += int(a["contour"].sum()); nc += int(c["contour"].sum())
        assert "frac_region" in i and "ring224" in i
    assert abs(nc - nb) / nb < 0.05                                    # misplaced vs part contour: < 5 %


# ---------------------------------------------------------------- ADR-017: 2x2 interior handling + budget control
def test_hed_bce_keep_none_is_the_pilot_loss_and_all_true_matches():
    from warden.losses.boundary import hed_bce
    g = torch.Generator().manual_seed(0)
    prob = torch.rand(3, 32, 32, generator=g).clamp(0.01, 0.99)
    t = torch.rand(3, 32, 32, generator=g) > 0.9
    a = hed_bce(prob, t)
    b = hed_bce(prob, t, keep=torch.ones_like(t))
    assert torch.allclose(a, b, atol=1e-7)


def test_interior_ignore_drops_exactly_the_non_target_interior():
    from warden.losses.boundary import HEDContour
    m = torch.from_numpy(DISK)[None, None]
    c = torch.from_numpy(contour_band(DISK, 2.0))[None, None]
    batch = {"present": torch.ones(1, 1), "mask224": m, "contour": c}
    Z = torch.zeros(1, 1, 14, 14, requires_grad=True)
    out = {"Zbar": Z}
    ln = HEDContour("part_contour", "negative")(out, batch)
    li = HEDContour("part_contour", "ignore")(out, batch)
    assert float(ln) != float(li)
    # interior response must not change the ignore-variant loss: raise the map only deep inside the disk
    Z2 = torch.zeros(1, 1, 14, 14); Z2[0, 0, 6:8, 6:8] = 5.0                 # cells well inside r = 40 (centre 112)
    li2 = HEDContour("part_contour", "ignore")({"Zbar": Z2}, batch)
    ln2 = HEDContour("part_contour", "negative")({"Zbar": Z2}, batch)
    assert abs(float(li2) - float(li)) < 1e-6 and float(ln2) > float(ln)


def test_budget_control_has_no_spatial_input():
    from warden.losses.ibs import MeanPresenceBCE
    Z = torch.randn(2, 9, 14, 14)
    perm = torch.randperm(196)
    Zp = Z.flatten(2)[..., perm].view_as(Z)                                    # scramble locations
    pres = (torch.rand(2, 9) > 0.5).float()
    assert torch.allclose(MeanPresenceBCE()({"Zbar": Z}, {"present": pres}),
                          MeanPresenceBCE()({"Zbar": Zp}, {"present": pres}), atol=1e-6)


def test_build_losses_adr017_arms():
    import yaml
    for name, expect in [("b_ignore_interior", {"region", "presence", "boundary"}),
                         ("ibs_ignore_interior", {"region", "presence", "boundary"}),
                         ("a_budget", {"region", "presence", "presence_mean"})]:
        arm = yaml.safe_load((ROOT / f"conf/arm/{name}.yaml").read_text())
        L = build_losses(arm, 9)
        assert set(L) == expect, name
        if "boundary" in L:
            assert L["boundary"].interior == "ignore"


def test_thickness_clipping_keeps_every_band():
    from warden.data.regions import clipped_shift
    for width in (3, 6, 10, 30):
        m = strip(width)
        phi = signed_distance(m)
        for d in (0, 4, 6, 8, 16):
            t = inward_band(m, d, 2.0, phi, clip=True)
            assert t.any() and not (t & ~m).any()
            depth = -phi[phi < 0].min()
            if depth >= d + 1:                                       # deep enough -> identical to unclipped
                assert np.array_equal(t, inward_band(m, d, 2.0, phi))
            assert clipped_shift(d, phi) <= d


@pytest.mark.skipif(not (DATA / "meta").exists(), reason="RIVAL10 not downloaded")
@pytest.mark.parametrize("size,stride", [(224, 8), (224, 32), (448, 16)])
def test_dataset_resolution_axis(size, stride):
    """Mechanism Gate resolution axis: input size / stride reach the dataset geometry (default stays 224 / 16)."""
    from warden.data.dataset import RivalParts, load_same_class_groups
    from warden.data.splits import load_splits
    splits = load_splits(str(ROOT / "splits/rival10_v1.json"))
    groups = load_same_class_groups(ROOT / "results/audit/g0_verdict.json")
    it = RivalParts(str(DATA), splits["val"][:1], splits, ["wings"], groups, train=False, size=size, stride=stride)[0]
    assert it["image"].shape[-1] == size and it["mask224"].shape[-1] == size
    assert it["frac"].shape[-1] == size // stride and it["I"].shape[-1] == size // stride
