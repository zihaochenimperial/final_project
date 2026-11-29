"""Arms B / C / C2 / C3 / C4: HED class-balanced BCE on a contour-like target at 224 px.

target:
  part_contour           B   : the part's own contour band (|phi| <= 1 px)
  perturbed_contour      C4  : dataset already returns the contour of the perturbed mask
  pidinet_edge           C   : top-k PiDiNet edge pixels inside the object bbox, k = #contour pixels (matched)
  shuffled_part_contour  C2  : the same part's contour from another image in the batch, bbox-aligned
  wrong_part_contour     C3  : the contour of a different present part of the same image
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def hed_bce(prob, target, eps=1e-6, keep=None):
    """Class-balanced BCE (Xie & Tu 2015). prob/target: (N, H, W). Returns mean over N.

    keep (optional, bool (N, H, W)): pixels that take part in the loss; the others are ignored. Class balance and the
    mean are then computed over the kept pixels only. keep=None is exactly the original (pilot) loss.
    """
    t = target.float()
    if keep is None:
        n = t[0].numel()
        pos = t.flatten(1).sum(1)
        beta = ((n - pos) / n).view(-1, 1, 1)
        l = -(beta * t * torch.log(prob + eps) + (1 - beta) * (1 - t) * torch.log(1 - prob + eps))
        return l.flatten(1).mean(1)
    k = keep.float()
    n = k.flatten(1).sum(1).clamp_min(1)
    pos = (t * k).flatten(1).sum(1)
    beta = ((n - pos) / n).view(-1, 1, 1)
    l = -(beta * t * torch.log(prob + eps) + (1 - beta) * (1 - t) * torch.log(1 - prob + eps)) * k
    return l.flatten(1).sum(1) / n


def _bbox(m):
    ys, xs = torch.nonzero(m, as_tuple=True)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _paste(src_contour, src_mask, dst_mask):
    """Crop src contour to its mask bbox and resize into the dst mask bbox."""
    y0, y1, x0, x1 = _bbox(src_mask)
    Y0, Y1, X0, X1 = _bbox(dst_mask)
    crop = src_contour[y0:y1, x0:x1].float()[None, None]
    res = F.interpolate(crop, size=(Y1 - Y0, X1 - X0), mode="nearest")[0, 0] > 0.5
    out = torch.zeros_like(dst_mask)
    out[Y0:Y1, X0:X1] = res
    return out


class HEDContour(nn.Module):
    def __init__(self, target="part_contour", interior="negative"):
        super().__init__()
        self.target = target
        if interior not in ("negative", "ignore"):
            raise ValueError(interior)
        self.interior = interior        # PLAN_v3 2x2: "ignore" drops part-interior pixels that are not target
        self.last_pos_pixels = 0

    def _targets(self, batch):
        present = (batch["present"] > 0) & batch["mask224"].flatten(2).any(-1)
        contour, mask = batch["contour"], batch["mask224"]
        B, P = present.shape
        tgt = torch.zeros_like(contour)
        valid = torch.zeros_like(present)
        for b in range(B):
            for p in range(P):
                if not present[b, p]:
                    continue
                if self.target in ("part_contour", "perturbed_contour", "inward_band", "misplaced_contour"):
                    tgt[b, p] = contour[b, p]
                elif self.target == "pidinet_edge":
                    k = int(contour[b, p].sum())
                    e = batch["edge"][b].float()
                    y0, y1, x0, x1 = _bbox(batch["objmask"][b] if batch["objmask"][b].any() else mask[b, p])
                    box = torch.zeros_like(e, dtype=torch.bool)
                    box[y0:y1, x0:x1] = True
                    score = torch.where(box, e, torch.full_like(e, -1.0)).flatten()
                    idx = torch.topk(score, k).indices
                    t = torch.zeros_like(score, dtype=torch.bool)
                    t[idx] = True
                    tgt[b, p] = t.view_as(e)
                elif self.target == "shuffled_part_contour":
                    donors = [d for d in range(B) if d != b and present[d, p]]
                    if not donors:
                        continue
                    d = donors[torch.randint(len(donors), (1,)).item()]
                    tgt[b, p] = _paste(contour[d, p], mask[d, p], mask[b, p])
                elif self.target == "wrong_part_contour":
                    others = [o for o in range(P) if o != p and present[b, o]]
                    if not others:
                        continue
                    tgt[b, p] = contour[b, others[torch.randint(len(others), (1,)).item()]]
                else:
                    raise ValueError(self.target)
                valid[b, p] = bool(tgt[b, p].any())   # empty target (e.g. thin part, large inward shift) -> no term
        return tgt, valid

    def forward(self, out, batch):
        tgt, valid = self._targets(batch)
        if not valid.any():
            return out["Zbar"].sum() * 0
        size = tgt.shape[-2:]
        prob = torch.sigmoid(F.interpolate(out["Zbar"], size=size, mode="bilinear", align_corners=False))
        self.last_pos_pixels = int(tgt[valid].sum())
        keep = None
        if self.interior == "ignore":
            keep = ~(batch["mask224"] & ~tgt.bool())[valid]      # interior pixels that are not positives -> ignored
        return hed_bce(prob[valid], tgt[valid], keep=keep).mean()
