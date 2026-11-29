"""WARDEN terms: Fisher-annulus SNR, training-time CFAR threshold hinge, optional geometric flux.

All responses are Zbar at feature resolution (cells). I = part interior cells, O = annulus with
guard band O_{g,r} (both from the dataset). Null pool for CFAR = annulus responses of images where
the part is present ∪ global max responses of same-class images where it is absent.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _weighted_moments(x, w):
    s = w.sum()
    m = (w * x).sum() / s
    v = (w * (x - m) ** 2).sum() / s
    return m, v


class SNR(nn.Module):
    """L_SNR = -sum_p log(1 + D_p),  D_p = [(m_I - m_O)_+]^2 / (v_I + v_O + eps).

    Means come from the current batch (gradient path); variances are blended with a detached EMA
    across batches for stability. Pixel weights = q_p of the image (boundary quality) if qweight.

    Implementation note (ADR-009): the plan's hard positive part (.)_+ has zero gradient whenever
    m_I < m_O, which is the typical state at random init, so the term would be dead at the start.
    We use the smooth positive part softplus(beta * gap) / beta (beta = 5), which equals (.)_+ up to
    O(1/beta) for gap > 0 and keeps a small gradient for gap < 0.
    """

    def __init__(self, n_parts, ema=0.9, qweight=True, eps=1e-4, min_cells=4, beta=5.0):
        super().__init__()
        self.ema, self.qweight, self.eps, self.min_cells, self.beta = ema, qweight, eps, min_cells, beta
        self.register_buffer("v_ema", torch.full((n_parts, 2), float("nan")))
        self.last_D = None

    def forward(self, out, batch):
        Z = out["Zbar"]
        valid = (batch["present"] > 0)
        q = batch["q"] if self.qweight else torch.ones_like(batch["q"])
        terms, Ds = [], []
        for p in range(Z.shape[1]):
            vb = valid[:, p]
            I = batch["I"][vb, p] > 0
            O = batch["O"][vb, p] > 0
            if I.sum() < self.min_cells or O.sum() < self.min_cells:
                continue
            w = q[vb, p].view(-1, 1, 1).expand_as(I)
            z = Z[vb, p]
            mI, vI = _weighted_moments(z[I], w[I])
            mO, vO = _weighted_moments(z[O], w[O])
            vb_ = torch.stack([vI, vO])
            if torch.isnan(self.v_ema[p]).any():
                self.v_ema[p] = vb_.detach()
            else:
                self.v_ema[p] = self.ema * self.v_ema[p] + (1 - self.ema) * vb_.detach()
            var = 0.5 * (vI + vO) + 0.5 * self.v_ema[p].sum()
            D = (F.softplus(self.beta * (mI - mO)) / self.beta) ** 2 / (var + self.eps)
            terms.append(-torch.log1p(D))
            Ds.append(D.detach())
        self.last_D = torch.stack(Ds) if Ds else None
        return torch.stack(terms).mean() if terms else Z.sum() * 0


class CFAR(nn.Module):
    """Training-time CFAR hinge with an EMA/queue (1 - alpha) quantile threshold (stop-grad)."""

    def __init__(self, n_parts, alpha=0.05, temperature=1.0, queue=1024):
        super().__init__()
        self.alpha, self.T, self.Q = alpha, temperature, queue
        self.register_buffer("queue", torch.full((n_parts, queue), float("nan")))
        self.register_buffer("ptr", torch.zeros(n_parts, dtype=torch.long))
        self.register_buffer("tau", torch.zeros(n_parts))

    @torch.no_grad()
    def _push(self, p, vals):
        vals = vals.flatten()[-self.Q:].to(self.queue.dtype)   # AMP on CUDA yields fp16
        n = vals.numel()
        idx = (self.ptr[p] + torch.arange(n, device=vals.device)) % self.Q
        self.queue[p, idx] = vals
        self.ptr[p] = (self.ptr[p] + n) % self.Q
        q = self.queue[p][~torch.isnan(self.queue[p])]
        if q.numel() >= int(1 / self.alpha):
            self.tau[p] = torch.quantile(q, 1 - self.alpha)

    def forward(self, out, batch):
        Z = out["Zbar"]
        zmax = Z.flatten(2).amax(-1)                                   # (B, P)
        present = batch["present"] > 0
        absent = ~present
        same_absent = absent & (batch["same_class"] > 0)
        losses = []
        for p in range(Z.shape[1]):
            O = batch["O"][:, p] > 0
            null = torch.cat([Z[present[:, p], p][O[present[:, p]]], zmax[same_absent[:, p], p]])
            if null.numel():
                self._push(p, null.detach())
            tau = self.tau[p]
            if absent[:, p].any():
                losses.append(F.softplus((zmax[absent[:, p], p] - tau) / self.T).mean())
            I = batch["I"][:, p] > 0
            pres = present[:, p] & I.flatten(1).any(1)
            if pres.any():
                zin = torch.where(I[pres], Z[pres, p], torch.full_like(Z[pres, p], -1e4)).flatten(1).amax(1)
                losses.append(F.softplus((tau - zin) / self.T).mean())
        return torch.stack(losses).mean() if losses else Z.sum() * 0


def _grad(x):
    """Central differences on (N, H, W) -> (gy, gx), replicate padding."""
    xp = F.pad(x[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    gy = (xp[:, 2:, 1:-1] - xp[:, :-2, 1:-1]) / 2
    gx = (xp[:, 1:-1, 2:] - xp[:, 1:-1, :-2]) / 2
    return gy, gx


class Flux(nn.Module):
    """L_flux = -sum q * <grad A, -grad phi> / (|grad A| + eps) over B ∪ O (optional term)."""

    def forward(self, out, batch, eps=1e-6):
        v = batch["present"] > 0
        if not v.any():
            return out["Zbar"].sum() * 0
        A = torch.sigmoid(out["Zbar"][v])
        phi = batch["phi_cell"][v]
        region = (batch["B"][v] + batch["O"][v]) > 0
        ay, ax = _grad(A)
        py, px = _grad(phi)
        cos = -(ay * py + ax * px) / (torch.sqrt(ay ** 2 + ax ** 2) + eps)
        w = batch["q"][v].view(-1, 1, 1) * region
        return -(cos * w).sum() / w.sum().clamp_min(1)
