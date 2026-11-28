"""Boundary-quality statistics computed from the mask alone (EXPERIMENT_PLAN §5.3).

q_p never looks at the image or the model, so it cannot leak image-edge
information into the boundary arms.  The composite used for weighting is
fixed in PREREG; by default q = morphological IoU stability.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def boundary_pixels(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, bool)
    return m & ~ndimage.binary_erosion(m, structure=np.ones((3, 3), bool), border_value=0)


def morph_stability(mask: np.ndarray, px: int = 1) -> float:
    """Mean IoU between M and its ±px morphological perturbations (3x3 cross SE)."""
    m = np.asarray(mask, bool)
    se = ndimage.generate_binary_structure(2, 1)
    dil = ndimage.binary_dilation(m, se, iterations=px)
    ero = ndimage.binary_erosion(m, se, iterations=px, border_value=0)
    return 0.5 * (_iou(m, dil) + _iou(m, ero))


def perimeter_area_ratio(mask: np.ndarray) -> float:
    """Boundary pixels / sqrt(area): the isoperimetric-like constant kappa (disk ~ 2*sqrt(pi))."""
    m = np.asarray(mask, bool)
    a = m.sum()
    return float(boundary_pixels(m).sum() / np.sqrt(a)) if a else float("nan")


def vertex_density(mask: np.ndarray, tolerance: float = 1.0) -> float:
    """Polygon vertices per boundary pixel after Douglas-Peucker simplification.

    RIVAL10 masks are rasterised polygons, so a coarse polygon gives a low
    vertex density (long straight segments).
    """
    from skimage import measure

    m = np.asarray(mask, bool)
    n_b = boundary_pixels(m).sum()
    if n_b == 0:
        return float("nan")
    contours = measure.find_contours(np.pad(m, 1).astype(float), 0.5)
    n_v = sum(len(measure.approximate_polygon(c, tolerance)) - 1 for c in contours)
    return float(n_v / n_b)


def mask_quality(mask: np.ndarray) -> dict:
    m = np.asarray(mask, bool)
    st = morph_stability(m)
    return {
        "area": int(m.sum()),
        "n_components": int(ndimage.label(m)[1]),
        "kappa": perimeter_area_ratio(m),
        "vertex_density": vertex_density(m),
        "morph_stability": st,
        "q": st,
    }
