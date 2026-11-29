"""Mechanism controls: C5 annulus-only, D2 Kervadec SDF boundary loss, D3 PPC-port."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AnnulusOnly(nn.Module):
    """C5: BCE on sigmoid(Zbar) with I cells as positives and annulus O cells as negatives (no Fisher/CFAR)."""

    def forward(self, out, batch, eps=1e-6):
        v = batch["present"] > 0
        I, O = batch["I"][v] > 0, batch["O"][v] > 0
        if not v.any() or not (I.any() and O.any()):
            return out["Zbar"].sum() * 0
        z = out["Zbar"][v]
        pos = F.softplus(-z[I]).sum()        # -log sigmoid
        neg = F.softplus(z[O]).sum()         # -log(1 - sigmoid)
        return (pos + neg) / (I.sum() + O.sum())


class KervadecSDF(nn.Module):
    """D2: boundary loss = mean_u phi(u) * sigmoid(Zbar(u)) (phi in cell units, negative inside)."""

    def forward(self, out, batch):
        v = (batch["present"] > 0) & (batch["frac"].flatten(2).sum(-1) > 0)
        if not v.any():
            return out["Zbar"].sum() * 0
        return (batch["phi_cell"][v] * torch.sigmoid(out["Zbar"][v])).mean()


class PPCPort(nn.Module):
    """D3: re-implementation of the peripheral prototypical contrast idea (arXiv 2611.02305).

    For each present part: prototype c = mean of L2-normalised concept-layer activations over I;
    positives = I cells, negatives = isotropic peripheral band {0 < phi <= delta} outside the part.
    InfoNCE per positive: -log e^{c·z_i/t} / (e^{c·z_i/t} + sum_j e^{c·z_j/t}).
    NOTE: verify against the paper's exact formulation before Phase 2 (re-implementation).
    """

    def __init__(self, delta_cells=2, temperature=0.1):
        super().__init__()
        self.delta, self.t = delta_cells, temperature

    def forward(self, out, batch):
        a = F.normalize(out["act"], dim=1)                          # (B, C, H, W)
        losses = []
        for b, p in torch.nonzero(batch["present"] > 0, as_tuple=False).tolist():
            I = batch["I"][b, p] > 0
            phi = batch["phi_cell"][b, p]
            N = (phi > 0) & (phi <= self.delta)
            if I.sum() == 0 or N.sum() == 0:
                continue
            zi, zn = a[b][:, I].T, a[b][:, N].T                     # (nI, C), (nN, C)
            c = F.normalize(zi.mean(0), dim=0)
            sp = zi @ c / self.t
            sn = torch.logsumexp(zn @ c / self.t, 0)
            losses.append((-sp + torch.logaddexp(sp, sn.expand_as(sp))).mean())
        return torch.stack(losses).mean() if losses else out["Zbar"].sum() * 0
