"""Torch dataset for concept-filter training (TASK-006).

Each item gives the image, class label and, for every included part p:
  present[p], same_class[p] (image class is a same-class group of p), q[p],
  mask224[p]   bool part mask after the joint augmentation (pixel resolution)
  contour[p]   HED target band (|phi| <= 1 px) at 224
  I/O/B[p]     feature-resolution regions from snp geometry (stride 16, guard g, ring r)
  frac[p]      cell occupancy, phi_cell[p] signed distance in cell units (for D2)
All arms share this geometry (rules/experiments.md).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .quality import morph_stability
from .regions import annulus, area_downsample, contour_band, eroded_mask, inward_band, misplaced_contour, signed_distance
from .rival10 import ALL_ATTRS, Rival10
from .splits import TestSetGuard

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_same_class_groups(path) -> dict[str, list[str]]:
    v = json.loads(Path(path).read_text())
    return {p: d["groups"] for p, d in v["parts"].items()}


class RivalParts(Dataset):
    def __init__(self, root, ids, splits, parts, same_class_groups, train=True, size=224, stride=16,
                 g_cells=1.0, r_cells=1.0, crop_scale=(0.6, 1.0), hflip=True, edge_dir=None,
                 perturb_px: float = 0.0, band_shift_px: float | None = None, band_width_px: float = 2.0,
                 misplace_px: int = 0, erode_px: float = 0.0, ring_px: tuple | None = None,
                 band_clip: bool = False):
        TestSetGuard(splits).check(ids)
        self.ds = Rival10(root)
        recs = {}
        test_ids = set(splits.get("test", []))
        # official test records are only enumerated when the guard above allowed test ids (final_eval.py)
        for split in ("train", "test") if test_ids.intersection(ids) else ("train",):
            for r in self.ds.records(split):
                recs[r.id] = r
        self.recs = [recs[i] for i in ids]
        self.parts = list(parts)
        self.groups = same_class_groups
        self.train, self.size, self.stride = train, size, stride
        self.g, self.r = g_cells, r_cells
        self.crop_scale, self.hflip = crop_scale, hflip
        self.edge_dir = Path(edge_dir) if edge_dir else None
        self.perturb_px = perturb_px     # C4: contour of M dilated/eroded by perturb_px (Hausdorff = perturb_px)
        # PLAN_v3 (TASK-108); all default to "off", so existing arms get exactly the same items as before
        self.band_shift_px, self.band_width_px = band_shift_px, band_width_px   # inward-shifted positive band
        self.band_clip = band_clip       # ADR-019 thickness clipping of the inward shift
        self.misplace_px = misplace_px   # misplaced contour: part contour translated by this many px
        self.erode_px = erode_px         # region target from the mask eroded by this many px
        self.ring_px = ring_px           # (g, w) px: pixel annulus for the annulus-negative / leakage-energy terms

    def __len__(self):
        return len(self.recs)

    def _aug_params(self, rng):
        if not self.train:
            return None
        s = self.size
        for _ in range(10):
            area = s * s * rng.uniform(*self.crop_scale)
            ar = np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3)))
            w, h = int(round(np.sqrt(area * ar))), int(round(np.sqrt(area / ar)))
            if 0 < w <= s and 0 < h <= s:
                return rng.integers(0, s - h + 1), rng.integers(0, s - w + 1), h, w, bool(rng.random() < 0.5 and self.hflip)
        return 0, 0, s, s, bool(rng.random() < 0.5 and self.hflip)

    def _apply(self, im: Image.Image, prm, resample):
        if prm is None:
            return im.resize((self.size, self.size), resample)
        i, j, h, w, flip = prm
        im = im.crop((j, i, j + w, i + h)).resize((self.size, self.size), resample)
        return im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im

    def __getitem__(self, k):
        rec = self.recs[k]
        rng = np.random.default_rng(random.getrandbits(32)) if self.train else None
        prm = self._aug_params(rng) if self.train else None
        img = np.asarray(self._apply(self.ds.image(rec), prm, Image.BILINEAR), np.float32) / 255.0
        img = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1).copy())
        labels = self.ds.attr_labels(rec)
        masks = self.ds.part_masks(rec, self.parts)
        P, S, F = len(self.parts), self.size, self.size // self.stride
        out = {k_: np.zeros((P, F, F), np.float32) for k_ in ("I", "O", "B", "frac", "phi_cell")}
        mask224 = np.zeros((P, S, S), bool)
        frac_region = np.zeros((P, F, F), np.float32) if self.erode_px > 0 else None
        ring224 = np.zeros((P, S, S), bool) if self.ring_px else None
        contour = np.zeros((P, S, S), bool)
        present = np.zeros(P, np.float32)
        q = np.ones(P, np.float32)
        same = np.array([rec.cls in self.groups.get(p, []) for p in self.parts], np.float32)
        edge = None
        if self.edge_dir is not None:                       # soft PiDiNet edge map, uint8 0..255
            e = np.load(self.edge_dir / f"{rec.id}.npy")
            edge = np.asarray(self._apply(Image.fromarray(e), prm, Image.BILINEAR), np.float32) / 255.0
        om = self.ds.object_mask(rec)
        objmask = np.zeros((S, S), bool) if om is None else \
            np.asarray(self._apply(Image.fromarray(om.astype(np.uint8) * 255), prm, Image.NEAREST)) > 127
        for pi, p in enumerate(self.parts):
            present[pi] = labels[ALL_ATTRS.index(p)]
            m = masks.get(p)
            if m is None:
                continue
            m = np.asarray(self._apply(Image.fromarray(m.astype(np.uint8) * 255), prm, Image.NEAREST)) > 127
            if not m.any() or m.all():
                continue
            mask224[pi] = m
            phi = signed_distance(m)
            if self.perturb_px > 0:
                sign = 1 if (rng is None or rng.random() < 0.5) else -1
                mp = phi <= sign * self.perturb_px
                if mp.any() and not mp.all():
                    contour[pi] = contour_band(mp, 2.0)
            elif self.band_shift_px is not None:
                contour[pi] = inward_band(m, self.band_shift_px, self.band_width_px, phi, clip=self.band_clip)
            else:
                contour[pi] = contour_band(m, 2.0, phi)
            if self.misplace_px > 0:
                contour[pi] = misplaced_contour(contour[pi], self.misplace_px, f"{rec.id}:{p}")
            if frac_region is not None:
                frac_region[pi] = area_downsample(eroded_mask(m, self.erode_px, phi), self.stride)
            if ring224 is not None:
                ring224[pi] = annulus(m, self.ring_px[0], self.ring_px[1], phi)
            phic = area_downsample(phi, self.stride) / self.stride
            out["phi_cell"][pi] = phic
            out["frac"][pi] = area_downsample(m, self.stride)
            out["I"][pi] = phic <= 0
            out["O"][pi] = (phic > self.g) & (phic <= self.g + self.r)
            out["B"][pi] = (phic > -self.r) & (phic <= 0)
            q[pi] = morph_stability(m)
        item = {"image": img, "label": rec.label, "present": torch.from_numpy(present),
                "same_class": torch.from_numpy(same), "q": torch.from_numpy(q),
                "mask224": torch.from_numpy(mask224), "contour": torch.from_numpy(contour),
                "objmask": torch.from_numpy(objmask),
                "id": rec.id}
        item.update({k_: torch.from_numpy(v) for k_, v in out.items()})
        if edge is not None:
            item["edge"] = torch.from_numpy(edge)
        if frac_region is not None:
            item["frac_region"] = torch.from_numpy(frac_region)
        if ring224 is not None:
            item["ring224"] = torch.from_numpy(ring224)
        return item
