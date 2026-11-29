#!/usr/bin/env python
"""Presence head diagnostics (chat-side decision 4, 2026-11-29). Read-only, val only, six pilot checkpoints.

1. share of presence BCE in the total training gradient at the end of training (val batches, model in eval mode),
   w.r.t. all trainable parameters and w.r.t. the concept layer; step-0 share follows from the calibration rule
2. learning curves of the lambda-weighted terms from the pilot run histories (every 50 steps)
3. presence-logit distribution by group (present / same-class absent / other-class absent) and calibration of
   sigmoid(logit): ECE (15 bins), mean predicted vs observed positive rate, per part
Writes results/audit/presence/{grad_share.csv, curves.csv, logits.csv, calibration.csv} and
docs/audit/figs_presence_curves.png (loss curves only; no dataset content).
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, RUN_IDS, load_ckpt, loader, pilot_summary, to_dev, val_dataset  # noqa: E402

from warden.losses import build_losses  # noqa: E402

OUT = ROOT / "results/audit/presence"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def wcsv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


def flat_grad(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for x, p in zip(g, params)])


def grad_share(n_batches=4):
    rows = []
    for key in RUN_IDS:
        model, cfg = load_ckpt(*key, DEV)
        lam = pilot_summary(*key)["lambdas"]
        losses = {k: v.to(DEV) for k, v in build_losses(cfg["arm"], len(cfg["data"]["parts"])).items()}
        if "cfar" in losses:                    # warm tau as in TASK-102 (not saved in the checkpoint)
            with torch.no_grad():
                for i, b in enumerate(loader(val_dataset(cfg, split="train"), 64)):
                    if i == 20:
                        break
                    b = to_dev(b, DEV); losses["cfar"](model(b["image"]), b)
        groups = {"all_params": [p for p in model.parameters() if p.requires_grad], "concept_layer": list(model.concept.parameters())}
        acc = {g: {} for g in groups}
        for i, b in enumerate(loader(val_dataset(cfg), 64)):
            if i == n_batches:
                break
            b = to_dev(b, DEV)
            out = model(b["image"])
            terms = {"ce": F.cross_entropy(out["logits"], b["label"])}
            terms.update({k: lam.get(k, 0.0) * L(out, b) for k, L in losses.items()})
            for g, params in groups.items():
                vec = {k: flat_grad(v, params) for k, v in terms.items()}
                total = sum(vec.values())
                aux_total = sum(v for k, v in vec.items() if k != "ce")
                for k, v in vec.items():
                    a = acc[g].setdefault(k, {"norm": [], "share_of_total_norm": [], "projection_on_total": [], "share_of_aux_norm_sum": []})
                    a["norm"].append(float(v.norm()))
                    a["share_of_total_norm"].append(float(v.norm() / total.norm()))
                    a["projection_on_total"].append(float(v @ total / total.norm() ** 2))   # sums to 1 over terms
                    a["share_of_aux_norm_sum"].append(float(v.norm() / sum(vec[j].norm() for j in vec if j != "ce")) if k != "ce" else float("nan"))
        for g in groups:
            for k, a in acc[g].items():
                rows.append({"run": f"{key[0]}{key[1]}", "params": g, "term": k, "lambda": lam.get(k, 1.0),
                             **{m: float(np.mean(v)) for m, v in a.items()}})
    wcsv("grad_share.csv", rows)
    return rows


def curves():
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, arm in zip(axes, ("a", "b", "warden")):
        for s, ls in ((0, "-"), (1, "--")):
            j = pilot_summary(arm, s)
            lam = j["lambdas"]
            for h in j["history"]:
                r = {"run": f"{arm}{s}", "step": h["step"], "ce": h["ce"]}
                for k in lam:
                    r[f"weighted_{k}"] = lam[k] * h[k]
                    r[f"raw_{k}"] = h[k]
                rows.append(r)
            steps = [h["step"] for h in j["history"]]
            ax.plot(steps, [h["presence"] for h in j["history"]], ls, label=f"presence raw s{s}")
            ax.plot(steps, [lam["presence"] * h["presence"] for h in j["history"]], ls, label=f"presence × λ s{s}")
            ax.plot(steps, [h["ce"] for h in j["history"]], ls, alpha=.5, label=f"CE s{s}")
        ax.set_yscale("log"); ax.set_title({"a": "region-only", "b": "part-boundary", "warden": "WARDEN"}[arm]); ax.set_xlabel("step")
    axes[0].legend(fontsize=7); fig.tight_layout()
    fig.savefig(ROOT / "docs/audit/figs_presence_curves.png", dpi=80); plt.close(fig)
    keys = sorted({k for r in rows for k in r})
    for r in rows:
        for k in keys:
            r.setdefault(k, "")
    rows = [{k: r[k] for k in keys} for r in rows]
    wcsv("curves.csv", rows)


@torch.no_grad()
def logits():
    _, cfg = load_ckpt("a", 0)
    ds = val_dataset(cfg)
    parts = list(cfg["data"]["parts"])
    present = np.stack([ds[k]["present"].numpy() for k in range(len(ds))]) > 0
    same = np.stack([ds[k]["same_class"].numpy() for k in range(len(ds))]) > 0
    dist, cal = [], []
    for key in RUN_IDS:
        model, _ = load_ckpt(*key, DEV)
        s = np.concatenate([model(to_dev(b, DEV)["image"])["presence"].float().cpu().numpy() for b in loader(ds, 64)])
        groups = {"present": present, "same_class_absent": (~present) & same, "other_class_absent": (~present) & (~same)}
        for g, msk in groups.items():
            v = s[msk]
            dist.append({"run": f"{key[0]}{key[1]}", "group": g, "n": int(msk.sum()), "mean": float(v.mean()),
                         **{f"q{q}": float(np.percentile(v, q)) for q in (5, 25, 50, 75, 95)},
                         "share_logit_gt_0": float((v > 0).mean())})
        p = 1 / (1 + np.exp(-s)); y = present.astype(float)
        bins = np.linspace(0, 1, 16); idx = np.clip(np.digitize(p.ravel(), bins) - 1, 0, 14)
        ece = sum(abs(p.ravel()[idx == i].mean() - y.ravel()[idx == i].mean()) * (idx == i).mean() for i in range(15) if (idx == i).any())
        cal.append({"run": f"{key[0]}{key[1]}", "part": "ALL", "ECE_15bins": float(ece), "mean_pred": float(p.mean()), "observed_rate": float(y.mean())})
        for i, pt in enumerate(parts):
            cal.append({"run": f"{key[0]}{key[1]}", "part": pt, "ECE_15bins": "", "mean_pred": float(p[:, i].mean()), "observed_rate": float(y[:, i].mean())})
    wcsv("logits.csv", dist); wcsv("calibration.csv", cal)
    return dist, cal


def main():
    gs = grad_share()
    curves()
    dist, cal = logits()
    for r in gs:
        if r["term"] == "presence":
            print("grad", r["run"], r["params"], {k: round(r[k], 3) for k in ("lambda", "norm", "share_of_total_norm", "projection_on_total", "share_of_aux_norm_sum")})
    for r in dist:
        print("logit", r["run"], r["group"], round(r["mean"], 2), round(r["q50"], 2), round(r["share_logit_gt_0"], 3))
    for r in cal:
        if r["part"] == "ALL":
            print("cal", r)


if __name__ == "__main__":
    main()
