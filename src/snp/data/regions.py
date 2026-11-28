"""Region geometry for SurroundNP (EXPERIMENT_PLAN §5.2).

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
