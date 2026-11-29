"""PLAN_v3 ablation terms for the inward-shift family (TASK-108). Both act on present parts with a mask only,
on the 14x14 concept map bilinearly upsampled to 224 (the same comparison space as the boundary loss), and on the
pixel annulus O = {g < phi <= g + w} provided by the dataset as batch["ring224"].

AnnulusNegBCE   mean BCE(sigmoid(Z_up), 0) over O pixels            ("IBS + annulus negatives")
LeakageEnergy   sum_O r / (sum_{M u O} r + eps),  r = ReLU(Z_up)     ("IBS + L_LE"; optimises the evaluated
                quantity directly, so any claim based on it must be narrowed - PLAN_v3 §4.3)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _up(out, batch):
    return F.interpolate(out["Zbar"], size=batch["mask224"].shape[-2:], mode="bilinear", align_corners=False)


def _valid(batch):
    return (batch["present"] > 0) & batch["mask224"].flatten(2).any(-1) & batch["ring224"].flatten(2).any(-1)


class AnnulusNegBCE(nn.Module):
    def forward(self, out, batch):
        v = _valid(batch)
        if not v.any():
            return out["Zbar"].sum() * 0
        z = _up(out, batch)[v]
        O = batch["ring224"][v].float()
        bce = F.binary_cross_entropy_with_logits(z, torch.zeros_like(z), reduction="none")
        return ((bce * O).flatten(1).sum(1) / O.flatten(1).sum(1)).mean()


class LeakageEnergy(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, out, batch):
        v = _valid(batch)
        if not v.any():
            return out["Zbar"].sum() * 0
        r = F.relu(_up(out, batch)[v])
        O = batch["ring224"][v].float()
        Mk = batch["mask224"][v].float()
        eO = (r * O).flatten(1).sum(1)
        return (eO / (eO + (r * Mk).flatten(1).sum(1) + self.eps)).mean()
