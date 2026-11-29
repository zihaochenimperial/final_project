#!/usr/bin/env python
"""Screening precheck F3 (chat-side request; EXPLORATORY, pilot models = BEFORE the presence-head fix).
Audit-only occlusion on the region-only (A) and part-boundary (B) pilot models, seeds 0 and 1, val. Not eval-v2.

Conditions (fill = the image's per-channel mean, normalised space), each with a control:
  part      the part M                                  | part_rand  M translated to a random place (same area)
  near      near ring 0 < phi <= 16                      | near_rand  near ring translated (same area)
  far       far ring 16 < phi <= r_b, area ~= |M|        | far_rand   far ring translated (same area)
  ctx       phi > 0 replaced from a same-class val image where the part is absent
                                                          | ctx_ctrl   same compositing from a same-class image with the
                                                            part present, its part (dilated 16 px) mean-filled
Absent pairs: a pseudo-part = the mask of a present instance of the same part (deterministic pick) at its own
position; part/near/far edits and their random controls are applied around it; for ctx / ctx_ctrl absent images are
left unchanged. Random placement: <= 5 % overlap with {phi <= r_b}, >= 95 % inside the image, 50 seeded tries.
Output: results/audit/F3/{ap.csv, decomposition.json}.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, load_ckpt, to_dev, val_dataset  # noqa: E402

from warden.data.regions import signed_distance  # noqa: E402
from warden.eval import metrics as M  # noqa: E402

G = 16
CONDS = ["clean", "part", "part_rand", "near", "near_rand", "far", "far_rand", "ctx", "ctx_ctrl"]
CONTROL = {"part": "part_rand", "near": "near_rand", "far": "far_rand", "ctx": "ctx_ctrl"}
RUNS = [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
OUT = ROOT / "results/audit/F3"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def h(*a):
    return int.from_bytes(hashlib.sha256(":".join(map(str, a)).encode()).digest()[:8], "little")


def translate(region, protect, rng, tries=50):
    H, W = region.shape
    ys, xs = np.nonzero(region)
    n = len(ys)
    if n == 0:
        return None
    for _ in range(tries):
        dy, dx = rng.integers(-H + 1, H), rng.integers(-W + 1, W)
        y2, x2 = ys + dy, xs + dx
        inside = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        if inside.mean() < 0.95:
            continue
        out = np.zeros_like(region)
        out[y2[inside], x2[inside]] = True
        if (out & protect).sum() <= 0.05 * n:
            return out
    return None


def far_ring(phi, area):
    for r in range(G + 1, 224):
        ring = (phi > G) & (phi <= r)
        if ring.sum() >= area:
            return ring, r
    return (phi > G), 224


def main():
    _, cfg = load_ckpt("a", 0)
    ds = val_dataset(cfg)
    parts = list(cfg["data"]["parts"])
    items = [ds[k] for k in range(len(ds))]
    cls = [r.cls for r in ds.recs]
    present = np.stack([it["present"].numpy() for it in items]) > 0
    hasmask = np.stack([it["mask224"].flatten(1).any(1).numpy() for it in items])
    donors_present = {p: [k for k in range(len(items)) if present[k, i] and hasmask[k, i]] for i, p in enumerate(parts)}
    models = {r: load_ckpt(*r, DEV)[0] for r in RUNS}
    scores = {r: {c: {} for c in CONDS} for r in RUNS}
    excluded = {c: 0 for c in CONDS}
    batch_img, batch_key = [], []

    def flush():
        if not batch_img:
            return
        x = torch.stack(batch_img).to(DEV)
        with torch.no_grad(), torch.autocast(DEV.type, enabled=DEV.type == "cuda"):
            for r, m in models.items():
                pres = m(x)["presence"].float().cpu().numpy()
                for (c, k, pi), row in zip(batch_key, pres):
                    scores[r][c][(k, pi)] = float(row[pi])
        batch_img.clear(); batch_key.clear()

    def add(img, c, k, pi):
        batch_img.append(img); batch_key.append((c, k, pi))
        if len(batch_img) == 256:
            flush()

    for k, it in enumerate(items):
        img = it["image"]
        mean = img.mean((1, 2), keepdim=True)
        for pi, p in enumerate(parts):
            if present[k, pi] and not hasmask[k, pi]:
                continue                                            # present without a mask: unusable pair
            rng = np.random.default_rng(h(k, p))
            if present[k, pi]:
                m = it["mask224"][pi].numpy()
            else:
                dk = donors_present[p][h("donor", k, p) % len(donors_present[p])]
                m = items[dk]["mask224"][pi].numpy()
            if m.all():
                continue
            phi = signed_distance(m)
            area = int(m.sum())
            near = (phi > 0) & (phi <= G)
            far, rb = far_ring(phi, area)
            protect = phi <= rb
            regions = {"part": m, "near": near, "far": far}
            add(img, "clean", k, pi)
            for c, reg in regions.items():
                for cc, rr in ((c, reg), (CONTROL[c], translate(reg, protect, rng))):
                    if rr is None:
                        excluded[cc] += 1; continue
                    x = img.clone(); t = torch.from_numpy(rr)
                    x[:, t] = mean.expand_as(x)[:, t]
                    add(x, cc, k, pi)
            if present[k, pi]:
                same = [j for j in range(len(items)) if cls[j] == cls[k] and j != k]
                d_abs = [j for j in same if not present[j, pi]]
                d_pre = [j for j in same if present[j, pi] and hasmask[j, pi]]
                Mt = torch.from_numpy(m)
                if d_abs:
                    d = items[d_abs[h("ctx", k, p) % len(d_abs)]]["image"]
                    add(torch.where(Mt, img, d), "ctx", k, pi)
                else:
                    excluded["ctx"] += 1
                if d_pre:
                    dj = d_pre[h("ctxc", k, p) % len(d_pre)]
                    d = items[dj]["image"].clone()
                    dm = torch.from_numpy(signed_distance(items[dj]["mask224"][pi].numpy()) <= G)
                    d[:, dm] = d.mean((1, 2), keepdim=True).expand_as(d)[:, dm]
                    add(torch.where(Mt, img, d), "ctx_ctrl", k, pi)
                else:
                    excluded["ctx_ctrl"] += 1
            else:                                                  # absent: unchanged for ctx / ctx_ctrl
                add(img, "ctx", k, pi); add(img, "ctx_ctrl", k, pi)
        if k % 200 == 0:
            print(f"{k}/{len(items)}", flush=True)
    flush()

    OUT.mkdir(parents=True, exist_ok=True)
    rows, ap = [], {}
    for r in RUNS:
        for c in CONDS:
            per = []
            for pi, p in enumerate(parts):
                ks = [k for (k, q) in scores[r][c] if q == pi]
                s = np.array([scores[r][c][(k, pi)] for k in ks]); y = np.array([present[k, pi] for k in ks])
                per.append(M.average_precision(s, y) if y.any() else float("nan"))
            ap[(r, c)] = float(np.nanmean(per))
            rows.append({"run": f"{r[0]}{r[1]}", "condition": c, "AP_macro": ap[(r, c)], **{f"AP_{p}": v for p, v in zip(parts, per)}})
    with open(OUT / "ap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    dec = {"note": "EXPLORATORY; pilot models before the presence-head fix; not eval-v2", "excluded_pairs": excluded, "per_seed": {}}
    for s in (0, 1):
        g = {c: ap[(("b", s), c)] - ap[(("a", s), c)] for c in CONDS}
        L = {c: (1 - g[c] / g[CONTROL[c]]) if g[CONTROL[c]] > 0.01 else None for c in CONTROL}
        dec["per_seed"][s] = {"gain_B_minus_A": g, "share_of_gain_lost_L": L,
                              "AP_A_clean": ap[(("a", s), "clean")], "AP_B_clean": ap[(("b", s), "clean")],
                              "predicted_IBS_AP_A_plus_contour_share": (ap[(("a", s), "clean")] + (L["near"] or 0) * g["clean"])
                              if L["near"] is not None else None}
    (OUT / "decomposition.json").write_text(json.dumps(dec, indent=1))
    print(json.dumps(dec, indent=1))


if __name__ == "__main__":
    main()
