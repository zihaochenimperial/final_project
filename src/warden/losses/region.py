"""Arm A: Dice on parts present (soft cell occupancy target) + presence BCE."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _target(batch):
    # PLAN_v3 erode control: region target from the eroded mask when the dataset provides it
    return batch["frac_region"] if "frac_region" in batch else batch["frac"]


def _valid(batch):
    # present AND has a usable mask after augmentation
    return (batch["present"] > 0) & (_target(batch).flatten(2).sum(-1) > 0)


class DiceRegion(nn.Module):
    def forward(self, out, batch, eps=1.0):
        prob = torch.sigmoid(out["Zbar"])
        t = _target(batch)
        v = _valid(batch)
        if not v.any():
            return prob.sum() * 0
        num = 2 * (prob * t).flatten(2).sum(-1) + eps
        den = prob.flatten(2).sum(-1) + t.flatten(2).sum(-1) + eps
        return (1 - num / den)[v].mean()


class PresenceBCE(nn.Module):
    def forward(self, out, batch):
        return F.binary_cross_entropy_with_logits(out["presence"], batch["present"])
