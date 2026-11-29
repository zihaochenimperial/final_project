"""Region geometry for WARDEN (EXPERIMENT_PLAN §5.2).

Conventions
-----------
* ``phi`` is the signed Euclidean distance to the part boundary in **pixels**:
  negative inside the mask, positive outside.  Inside pixels get ``-d_in``
  (distance to the nearest outside pixel), outside pixels get ``+d_out``
  (distance to the nearest inside pixel).  So the first ring of outside
  pixels has ``phi == 1`` and the innermost boundary pixels have ``phi == -1``.
* dil(M, k) = {x : phi(x) <= k}  (Euclidean disk structuring element).
* Annulus with guard band:  O_{g,r} = dil(M, g+r) \\ dil(M, g) = {g < phi <= g+r}.
  With g = 0 this is the plain ring adjacent to the mask.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _as_bool(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {m.shape}")
    return m.astype(bool)


def signed_distance(mask: np.ndarray) -> np.ndarray:
    """Signed Euclidean distance (pixels): <0 inside, >0 outside.

    Empty mask -> +inf everywhere; full mask -> -inf everywhere.
    """
    m = _as_bool(mask)
    if not m.any():
        return np.full(m.shape, np.inf)
    if m.all():
        return np.full(m.shape, -np.inf)
    d_out = ndimage.distance_transform_edt(~m)  # distance to nearest inside pixel
    d_in = ndimage.distance_transform_edt(m)    # distance to nearest outside pixel
    return np.where(m, -d_in, d_out).astype(np.float64)


def annulus(mask: np.ndarray, g: float, r: float, phi: np.ndarray | None = None) -> np.ndarray:
    """O_{g,r} = {g < phi <= g + r} in pixel units."""
    if r <= 0 or g < 0:
        raise ValueError("need g >= 0 and r > 0")
    phi = signed_distance(mask) if phi is None else phi
    return (phi > g) & (phi <= g + r)


def inner_band(mask: np.ndarray, r: float, phi: np.ndarray | None = None) -> np.ndarray:
    """B = {-r < phi <= 0}: inner boundary band of width r (pixels)."""
    phi = signed_distance(mask) if phi is None else phi
    return (phi > -r) & (phi <= 0)


def contour_band(mask: np.ndarray, width_px: float = 2.0, phi: np.ndarray | None = None) -> np.ndarray:
    """Contour target for arm B (HED-style): pixels with |phi| <= width/2 around the boundary.

    With width 2 this selects the innermost and outermost boundary pixel rings
    (|phi| == 1).
    """
    phi = signed_distance(mask) if phi is None else phi
    return np.abs(phi) <= width_px / 2.0


def area_downsample(arr: np.ndarray, stride: int) -> np.ndarray:
    """Mean-pool a 2-D array by ``stride`` (shape must be divisible)."""
    a = np.asarray(arr, dtype=np.float64)
    h, w = a.shape
    if h % stride or w % stride:
        raise ValueError(f"shape {a.shape} not divisible by stride {stride}")
    return a.reshape(h // stride, stride, w // stride, stride).mean(axis=(1, 3))


def feature_regions(mask: np.ndarray, stride: int, g_cells: float = 1.0, r_cells: float = 1.0) -> dict:
    """Regions at feature resolution (cells), from the pixel SDF averaged per cell.

    Returns dict with boolean arrays ``I``, ``O`` (annulus with guard band),
    ``F`` (far background), ``B`` (inner band, width r_cells), the cell
    occupancy ``frac`` and the mixed-cell rate ``eta`` (fraction of cells
    touching the part that are only partially covered) -- the aliasing
    quantity of proposition P3.
    """
    m = _as_bool(mask)
    phi_px = signed_distance(m)
    if not np.isfinite(phi_px).all():
        raise ValueError("mask must be non-empty and not full")
    phi_cell = area_downsample(phi_px, stride) / stride
    frac = area_downsample(m, stride)
    I = phi_cell <= 0
    O = (phi_cell > g_cells) & (phi_cell <= g_cells + r_cells)
    B = (phi_cell > -r_cells) & (phi_cell <= 0)
    F = phi_cell > g_cells + r_cells
    touched = frac > 0
    eta = float(((frac > 0) & (frac < 1)).sum() / max(touched.sum(), 1))
    return {"I": I, "O": O, "B": B, "F": F, "frac": frac, "phi": phi_cell, "eta": eta}


def part_scale(mask: np.ndarray, stride: int) -> float:
    """s_p = sqrt(area_px) / stride."""
    return float(np.sqrt(_as_bool(mask).sum()) / stride)


# ----------------------------------------------------------------------------- PLAN_v3 §4.2 targets (TASK-108)
def clipped_shift(shift_px: float, phi: np.ndarray) -> float:
    """Thickness clipping (ADR-019): d_eff = min(d, max(depth - 1, 0)), depth = max inside distance (px).

    With w = 2 the band [-d_eff - 1, -d_eff + 1] then always contains the deepest pixel ring, so no part with a
    non-empty mask loses its band; parts deeper than d + 1 are unaffected.
    """
    depth = float(-phi[phi < 0].min()) if (phi < 0).any() else 0.0
    return min(float(shift_px), max(depth - 1.0, 0.0))


def inward_band(mask: np.ndarray, shift_px: float, width_px: float = 2.0, phi: np.ndarray | None = None,
                clip: bool = False) -> np.ndarray:
    """I_d = {-d - w/2 <= phi <= -d + w/2} ∩ M  (pixels; phi < 0 inside, never 0).

    d = 0, w = 2 keeps only the innermost ring (phi = -1); the part-boundary arm's target is |phi| <= 1, i.e. the
    same ring plus the outermost outside ring. Without clipping, thin parts give an empty band for large d;
    clip=True uses d_eff = clipped_shift(d, phi).
    """
    phi = signed_distance(mask) if phi is None else phi
    d = clipped_shift(shift_px, phi) if clip else shift_px
    return (phi >= -d - width_px / 2.0) & (phi <= -d + width_px / 2.0) & (phi < 0)


def misplaced_contour(contour: np.ndarray, shift_px: int, key: str) -> np.ndarray:
    """Translate a contour target by shift_px along one of 4 axis directions (no wrap-around).

    The direction keeps the most target pixels inside the image; ties are broken by a hash of ``key`` (image id +
    part), so the choice is deterministic and identical across seeds and epochs.
    """
    import hashlib

    c = np.asarray(contour, bool)
    h, w = c.shape
    order = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
    dirs = [(shift_px, 0), (-shift_px, 0), (0, shift_px), (0, -shift_px)]
    dirs = dirs[order % 4:] + dirs[:order % 4]
    best, best_n = None, -1
    for dy, dx in dirs:
        out = np.zeros_like(c)
        ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
        xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
        out[yd, xd] = c[ys, xs]
        if out.sum() > best_n:
            best, best_n = out, int(out.sum())
    return best


def eroded_mask(mask: np.ndarray, erode_px: float, phi: np.ndarray | None = None) -> np.ndarray:
    """Filled mask eroded by erode_px: {phi <= -erode_px} (erode_px = 0 returns the mask)."""
    phi = signed_distance(mask) if phi is None else phi
    return phi <= -erode_px if erode_px > 0 else phi < 0
