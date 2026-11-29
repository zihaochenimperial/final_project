#!/usr/bin/env python
"""TASK-004: pre-training (prior) quantities per part on FROZEN ImageNet ResNet-50 features (stride 16).

Train split only. For each part p (cells from warden.data.regions geometry, g = r = 1 cell):
  I = interior cells, O = annulus with guard band, F = far background (phi > g + r)
  D*_p      = Delta^T S^-1 Delta (Fisher deflection, part vs annulus)
  cos2_p    = cos^2 theta of the region-only optimal filter w_R (negatives O ∪ F, area weights)
  D_IO(w_R) = D* cos2  (P2 identity)
  probe gap = AUC(MLP) - AUC(linear) on I-vs-O cells, image-level held-out split (P1 linearity check)
Features are PCA-reduced to --dim dims (fit on pooled cells) with ridge = 1e-3 * tr(S)/d.
Writes results/prereg/theta_table.csv and theta_table.md (to be copied into PREREG §5 by the human).
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from warden.data.dataset import RivalParts, load_same_class_groups  # noqa: E402
from warden.data.rival10 import LOCAL_PARTS  # noqa: E402
from warden.data.splits import load_splits  # noqa: E402
from warden.eval.metrics import auroc  # noqa: E402
from warden.theory import deflection as T  # noqa: E402


def extract(args):
    import timm

    splits = load_splits(str(ROOT / "splits/rival10_v1.json"))
    groups = load_same_class_groups(ROOT / "results/audit/g0_verdict.json")
    rng = np.random.default_rng(0)
    ids = list(rng.choice(splits["train"], size=min(args.n_images, len(splits["train"])), replace=False))
    ds = RivalParts(args.root, ids, splits, LOCAL_PARTS, groups, train=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=32, num_workers=args.workers,
                                     collate_fn=lambda b: b)
    net = timm.create_model("resnet50.a1_in1k", pretrained=True, features_only=True, out_indices=(4,),
                            output_stride=16).eval()
    cells = {p: {"I": [], "O": [], "F": [], "img": {"I": [], "O": []}, "nO": 0, "nF": 0} for p in LOCAL_PARTS}
    k = 0
    with torch.no_grad():
        for items in dl:
            f = net(torch.stack([it["image"] for it in items]))[-1].permute(0, 2, 3, 1).numpy()  # B,14,14,C
            for b, it in enumerate(items):
                for pi, p in enumerate(LOCAL_PARTS):
                    if it["present"][pi] == 0 or it["I"][pi].sum() == 0:
                        continue
                    I = it["I"][pi].numpy() > 0
                    O = it["O"][pi].numpy() > 0
                    Fm = it["phi_cell"][pi].numpy() > 2
                    c = cells[p]
                    c["I"].append(f[b][I]); c["O"].append(f[b][O])
                    c["img"]["I"] += [k] * int(I.sum()); c["img"]["O"] += [k] * int(O.sum())
                    c["nO"] += int(O.sum()); c["nF"] += int(Fm.sum())
                    fi = np.flatnonzero(Fm.ravel())
                    if fi.size:
                        sel = rng.choice(fi, size=min(8, fi.size), replace=False)
                        c["F"].append(f[b].reshape(-1, f.shape[-1])[sel])
                k += 1
            print(f"features: {k}/{len(ds)} images", flush=True)
    return cells


def probe_auc(Xtr, ytr, Xte, yte, hidden=0, epochs=200, seed=0):
    torch.manual_seed(seed)
    Xtr, Xte = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xte, dtype=torch.float32)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    net = torch.nn.Linear(Xtr.shape[1], 1) if hidden == 0 else torch.nn.Sequential(
        torch.nn.Linear(Xtr.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
    y = torch.tensor(ytr, dtype=torch.float32)
    pw = torch.tensor((len(y) - y.sum()) / y.sum().clamp_min(1))
    for _ in range(epochs):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(net(Xtr)[:, 0], y, pos_weight=pw).backward()
        opt.step()
    with torch.no_grad():
        return auroc(net(Xte)[:, 0].numpy(), yte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("WARDEN_DATA_ROOT", ROOT / "data/raw/rival10"))
    ap.add_argument("--n_images", type=int, default=3000)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=ROOT / "results/prereg", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cells = extract(a)

    pool = np.concatenate([np.concatenate(cells[p][r]) for p in LOCAL_PARTS for r in ("I", "O", "F")
                           if cells[p][r]])
    mu0 = pool.mean(0)
    _, _, Vt = np.linalg.svd(pool[np.random.default_rng(0).choice(len(pool), min(20000, len(pool)), replace=False)] - mu0,
                             full_matrices=False)
    W = Vt[: a.dim].T
    proj = lambda x: (x - mu0) @ W  # noqa: E731

    verdict = json.loads((ROOT / "results/audit/g0_verdict.json").read_text())["parts"]
    rows = []
    for p in LOCAL_PARTS:
        c = cells[p]
        if not c["I"] or not c["O"] or not c["F"]:
            continue
        XI, XO, XF = proj(np.concatenate(c["I"])), proj(np.concatenate(c["O"])), proj(np.concatenate(c["F"]))
        (mI, SI), (mO, SO), (mF, SF) = T.moments(XI), T.moments(XO), T.moments(XF)
        ridge = 1e-3 * np.trace(SI + SO) / a.dim
        SIr, SOr = SI + ridge * np.eye(a.dim), SO + ridge * np.eye(a.dim)
        _, Dstar = T.optimal_filter(mI, mO, SIr, SOr)
        pi_O = c["nO"] / (c["nO"] + c["nF"])
        wR = T.region_only_filter(mI, SIr, mO, SOr, mF, SF + ridge * np.eye(a.dim), pi_O)
        cos2 = T.cos2_theta(wR, mI, mO, SIr, SOr)
        # image-level held-out probes (I vs O)
        imgI, imgO = np.array(c["img"]["I"]), np.array(c["img"]["O"])
        imgs = np.unique(np.r_[imgI, imgO])
        te_imgs = set(np.random.default_rng(1).choice(imgs, size=len(imgs) // 2, replace=False).tolist())
        X = np.r_[XI, XO]; y = np.r_[np.ones(len(XI)), np.zeros(len(XO))]
        te = np.array([i in te_imgs for i in np.r_[imgI, imgO]])
        lin = probe_auc(X[~te], y[~te], X[te], y[te], hidden=0)
        mlp = probe_auc(X[~te], y[~te], X[te], y[te], hidden=256)
        v = verdict[p]
        rows.append({"part": p, "n_I": len(XI), "n_O": len(XO), "pi_O": pi_O, "D_star": Dstar, "cos2_theta": cos2,
                     "D_IO_regiononly": Dstar * cos2, "auc_linear": lin, "auc_mlp": mlp, "probe_gap": mlp - lin,
                     "median_s": v["median_s"], "median_q": v["median_q"], "g0_pass": v["pass"]})
        print(rows[-1], flush=True)

    # preregistered ordinal prediction: z(1 - cos2) + z(log s) + z(q), equal weights (higher = larger gain)
    def z(x):
        x = np.asarray(x, float); return (x - x.mean()) / (x.std() + 1e-12)
    score = z([1 - r["cos2_theta"] for r in rows]) + z([np.log(r["median_s"]) for r in rows]) + z([r["median_q"] for r in rows])
    order = np.argsort(-score)
    for rank, i in enumerate(order, 1):
        rows[i]["pred_score"] = float(score[i]); rows[i]["pred_rank"] = rank
    cols = list(rows[0].keys())
    with open(a.out / "theta_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
    md = ["| part | cos²θ_p | D*_p | D_IO(w_R) | AUC lin | AUC MLP | MLP−lin | s_p | q_p | pred score | pred rank | G0 |",
          "|" + "---|" * 12]
    for r in sorted(rows, key=lambda r: r["pred_rank"]):
        md.append(f"| {r['part']} | {r['cos2_theta']:.3f} | {r['D_star']:.2f} | {r['D_IO_regiononly']:.2f} | "
                  f"{r['auc_linear']:.3f} | {r['auc_mlp']:.3f} | {r['probe_gap']:+.3f} | {r['median_s']:.2f} | "
                  f"{r['median_q']:.3f} | {r['pred_score']:+.2f} | {r['pred_rank']} | {'✅' if r['g0_pass'] else '❌'} |")
    (a.out / "theta_table.md").write_text("\n".join(md) + "\n")
    (a.out / "theta_meta.json").write_text(json.dumps(vars(a) | {"backbone": "resnet50.a1_in1k", "stride": 16,
                                                                "g_cells": 1, "r_cells": 1, "ridge": "1e-3*tr(S)/d"},
                                                       default=str, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
