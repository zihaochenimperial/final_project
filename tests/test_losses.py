"""Property tests for every arm's loss on synthetic batches (no data needed)."""
import numpy as np
import pytest
import torch

from warden.data.regions import area_downsample, contour_band, signed_distance
from warden.losses import (CFAR, SNR, AnnulusOnly, DiceRegion, Flux, HEDContour, KervadecSDF, PPCPort,
                           PresenceBCE, build_losses)
from warden.losses.boundary import hed_bce

S, STRIDE = 224, 16
F_ = S // STRIDE


def make_batch(B=4, P=2, seed=0):
    rng = np.random.default_rng(seed)
    keys = {k: np.zeros((B, P, F_, F_), np.float32) for k in ("I", "O", "B", "frac", "phi_cell")}
    mask224 = np.zeros((B, P, S, S), bool); contour = np.zeros_like(mask224)
    present = np.zeros((B, P), np.float32)
    for b in range(B):
        for p in range(P):
            if (b + p) % 3 == 2:
                continue                                   # absent
            yy, xx = np.mgrid[:S, :S]
            cy, cx, r = rng.integers(60, 160), rng.integers(60, 160), rng.integers(25, 45)
            m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
            phi = signed_distance(m)
            phic = area_downsample(phi, STRIDE) / STRIDE
            keys["I"][b, p] = phic <= 0; keys["O"][b, p] = (phic > 1) & (phic <= 2)
            keys["B"][b, p] = (phic > -1) & (phic <= 0); keys["frac"][b, p] = area_downsample(m, STRIDE)
            keys["phi_cell"][b, p] = phic
            mask224[b, p] = m; contour[b, p] = contour_band(m, 2, phi); present[b, p] = 1
    batch = {k: torch.from_numpy(v) for k, v in keys.items()}
    batch.update(mask224=torch.from_numpy(mask224), contour=torch.from_numpy(contour),
                 present=torch.from_numpy(present), same_class=torch.ones(B, P), q=torch.ones(B, P),
                 objmask=torch.from_numpy(mask224.any(1)), edge=torch.rand(B, S, S))
    return batch


def out_from(Zbar):
    B, P, H, W = Zbar.shape
    act = Zbar.repeat(1, 4, 1, 1).reshape(B, P * 4, H, W)
    return {"Zbar": Zbar, "presence": Zbar.flatten(2).amax(-1), "act": torch.cat([act, torch.randn(B, 8, H, W)], 1)}


def ideal_Z(batch, gap=4.0):
    return gap * batch["I"] - gap / 2


@pytest.fixture
def batch():
    return make_batch()


def test_ideal_beats_random(batch):
    good = out_from(ideal_Z(batch))
    torch.manual_seed(0)
    bad = out_from(torch.randn_like(batch["I"]))
    for L in [DiceRegion(), AnnulusOnly(), KervadecSDF(), HEDContour("part_contour")]:
        assert L(good, batch) < L(bad, batch), type(L).__name__


def test_snr_monotone_in_gap(batch):
    snr = SNR(2, ema=0.0)
    vals = [snr(out_from(ideal_Z(batch, g) + 0.1 * torch.randn_like(batch["I"])), batch).item() for g in (0.5, 2, 8)]
    assert vals[0] > vals[1] > vals[2]


def test_snr_ignores_far_background(batch):
    """Changing responses outside I ∪ O must not change L_SNR (null hypothesis = annulus only)."""
    z = ideal_Z(batch) + 0.1 * torch.randn_like(batch["I"])
    far = (batch["I"] + batch["O"]) == 0
    a = SNR(2, ema=0.0)(out_from(z), batch)
    b = SNR(2, ema=0.0)(out_from(torch.where(far, z + 100, z)), batch)
    assert torch.allclose(a, b)


def test_snr_gradient_flows(batch):
    z = torch.randn_like(batch["I"], requires_grad=True)
    SNR(2)(out_from(z), batch).backward()
    assert z.grad.abs().sum() > 0


def test_cfar_threshold_tracks_null_quantile(batch):
    c = CFAR(2, alpha=0.05, queue=4096)
    z = ideal_Z(batch) + torch.randn_like(batch["I"])
    for _ in range(5):
        c(out_from(z), batch)
    assert torch.isfinite(c.tau).all()
    present = batch["present"][:, 0] > 0
    null = z[present, 0][batch["O"][present, 0] > 0]
    assert abs(c.tau[0].item() - torch.quantile(null, 0.95).item()) < 0.5


def test_cfar_penalises_absent_false_alarms(batch):
    c = CFAR(2, alpha=0.05)
    z = ideal_Z(batch)
    c(out_from(z), batch)
    base = c(out_from(z), batch)
    absent = (batch["present"] == 0).view(*batch["present"].shape, 1, 1)
    loud = c(out_from(torch.where(absent, z + 10, z)), batch)
    assert loud > base


def test_flux_prefers_inward_rising_response(batch):
    good = out_from(-batch["phi_cell"])
    bad = out_from(batch["phi_cell"])
    assert Flux()(good, batch) < Flux()(bad, batch)


def test_hed_bce_balanced():
    t = torch.zeros(1, 10, 10, dtype=torch.bool); t[0, 0, 0] = True
    p_all_neg = torch.full((1, 10, 10), 1e-3); p_hit = p_all_neg.clone(); p_hit[0, 0, 0] = 0.99
    assert hed_bce(p_hit, t) < hed_bce(p_all_neg, t)


@pytest.mark.parametrize("target", ["pidinet_edge", "shuffled_part_contour", "wrong_part_contour"])
def test_control_targets_run_and_match_pixels(batch, target):
    L = HEDContour(target)
    v = L(out_from(torch.randn_like(batch["I"], requires_grad=True)), batch)
    assert torch.isfinite(v)
    if target == "pidinet_edge":       # positive pixel budget matched to B (fairness rule)
        B_ = HEDContour("part_contour"); B_(out_from(torch.randn_like(batch["I"])), batch)
        assert L.last_pos_pixels == B_.last_pos_pixels


def test_ppc_prefers_separated_features(batch):
    good = out_from(ideal_Z(batch))
    good["act"] = torch.cat([batch["I"].repeat(1, 4, 1, 1) * 2 - 1, torch.zeros(4, 8, F_, F_)], 1)
    bad = dict(good); bad["act"] = torch.ones_like(good["act"])
    assert PPCPort()(good, batch) < PPCPort()(bad, batch)


def test_presence_bce(batch):
    assert PresenceBCE()({"presence": (batch["present"] * 2 - 1) * 10}, batch) < 1e-3


def test_build_losses_per_arm():
    import yaml
    from pathlib import Path
    arms = {p.stem: yaml.safe_load(p.read_text()) for p in Path("conf/arm").glob("*.yaml")}
    assert build_losses(arms["p0"], 2) == {}
    assert set(build_losses(arms["a"], 2)) == {"region", "presence"}
    assert set(build_losses(arms["warden"], 2)) == {"region", "presence", "snr", "cfar"}
    assert "annulus_only" in build_losses(arms["c5"], 2)
    assert "sdf" in build_losses(arms["d2"], 2) and "ppc" in build_losses(arms["d3"], 2)
    for a in ("b", "c", "c2", "c3", "c4"):
        assert "boundary" in build_losses(arms[a], 2)
