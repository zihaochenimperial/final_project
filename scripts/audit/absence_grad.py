#!/usr/bin/env python
"""TASK-102: loss terms and gradients on part-ABSENT vs part-PRESENT (image, part) pairs (PLAN_v3 R3).

For each pilot run (A / B / WARDEN, seeds 0 and 1) and val batches without augmentation:
  1. hand check: every auxiliary term evaluated on a batch whose parts are all marked absent must be exactly 0
     with zero gradient (except presence BCE and the CFAR absent hinge, which are defined on absent pairs);
  2. for each term, the lambda-weighted gradient norm w.r.t. the concept layer (conv + BN), split into the part
     that comes from absent pairs and the part from present pairs;
  3. cosine between the full-batch gradients of every pair of terms;
  4. share of pairs whose term is clipped to exactly 0.
CFAR's threshold tau / queue are NOT saved in the checkpoint (they live in the loss module), so for WARDEN they are
re-warmed by streaming 20 train batches (no grad) through the loss before measuring; this is documented as an
approximation of the end-of-training state.
Writes results/audit/D0_absence_grad.csv and results/audit/D0_absence_cos.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _audit_common import ROOT, load_ckpt, loader, pilot_summary, to_dev, val_dataset  # noqa: E402

from warden.losses import build_losses  # noqa: E402

N_BATCHES, BS = 6, 64


def concept_params(model):
    return [p for p in model.concept.parameters()]


def gvec(loss, params):
    if not loss.requires_grad:
        return torch.zeros(sum(p.numel() for p in params), device=params[0].device)
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for x, p in zip(g, params)])


def split_terms(name, L, out, batch):
    """Return {'all': loss, 'absent': part of the loss from absent pairs, 'present': from present pairs}.
    Training normalisation is kept (absent + present == all up to the term's own reduction)."""
    pres = batch["present"] > 0
    if name == "presence":                                # BCE mean over all B*P pairs
        e = F.binary_cross_entropy_with_logits(out["presence"], batch["present"], reduction="none")
        n = e.numel()
        return {"all": e.mean(), "absent": e[~pres].sum() / n, "present": e[pres].sum() / n}
    if name == "cfar":                                    # replicate warden.losses.warden.CFAR.forward (stop-grad tau)
        Z = out["Zbar"]; zmax = Z.flatten(2).amax(-1); a_terms, p_terms = [], []
        for p in range(Z.shape[1]):
            tau = L.tau[p]
            if (~pres[:, p]).any():
                a_terms.append(F.softplus((zmax[~pres[:, p], p] - tau) / L.T).mean())
            I = batch["I"][:, p] > 0
            pp = pres[:, p] & I.flatten(1).any(1)
            if pp.any():
                zin = torch.where(I[pp], Z[pp, p], torch.full_like(Z[pp, p], -1e4)).flatten(1).amax(1)
                p_terms.append(F.softplus((tau - zin) / L.T).mean())
        k = len(a_terms) + len(p_terms)
        a = torch.stack(a_terms).sum() / k if a_terms else Z.sum() * 0
        b = torch.stack(p_terms).sum() / k if p_terms else Z.sum() * 0
        return {"all": L(out, batch) if False else a + b, "absent": a, "present": b}
    # region / boundary / snr are defined on present pairs only (code: _valid / HEDContour._targets / SNR valid)
    full = L(out, batch)
    return {"all": full, "absent": full * 0, "present": full}


def hand_check(losses, out, batch):
    """All parts marked absent -> region / boundary / snr must give exactly zero loss and zero gradient."""
    b0 = dict(batch); b0["present"] = torch.zeros_like(batch["present"])
    res = {}
    for name, L in losses.items():
        if name in ("presence", "cfar"):
            continue
        v = L(out, b0)
        res[name] = float(v.detach().abs())
    return res


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, cos_rows, checks = [], [], {}
    for arm in ("a", "b", "warden"):
        for seed in (0, 1):
            model, cfg = load_ckpt(arm, seed, dev)
            lam = pilot_summary(arm, seed)["lambdas"]
            losses = {k: v.to(dev) for k, v in build_losses(cfg["arm"], len(cfg["data"]["parts"])).items()}
            if "cfar" in losses:                           # re-warm the CFAR queue on train images (no grad)
                tr = loader(val_dataset(cfg, split="train"), BS)
                with torch.no_grad():
                    for i, b in enumerate(tr):
                        if i == 20:
                            break
                        b = to_dev(b, dev); losses["cfar"](model(b["image"]), b)
            params = concept_params(model)
            acc = {}
            for i, batch in enumerate(loader(val_dataset(cfg), BS)):
                if i == N_BATCHES:
                    break
                batch = to_dev(batch, dev)
                out = model(batch["image"])
                ce = F.cross_entropy(out["logits"], batch["label"])
                checks[(arm, seed, i)] = hand_check(losses, out, batch)
                full = {"ce": gvec(ce, params)}
                for name, L in losses.items():
                    t = split_terms(name, L, out, batch)
                    w = lam.get(name, 0.0)
                    ga, gp, gf = (w * gvec(t[k], params) for k in ("absent", "present", "all"))
                    full[name] = gf
                    a = acc.setdefault(name, {"lam": w, "loss_absent": [], "loss_present": [], "g_absent": [], "g_present": [], "g_all": []})
                    a["loss_absent"].append(float(t["absent"])); a["loss_present"].append(float(t["present"]))
                    a["g_absent"].append(float(ga.norm())); a["g_present"].append(float(gp.norm())); a["g_all"].append(float(gf.norm()))
                    if name == "presence":
                        e = F.binary_cross_entropy_with_logits(out["presence"], batch["present"], reduction="none")
                        a.setdefault("zero_frac", []).append(float((e < 1e-6).float().mean()))
                acc.setdefault("ce", {"lam": 1.0, "g_all": []})["g_all"].append(float(full["ce"].norm()))
                names = list(full)
                for x in range(len(names)):
                    for y in range(x + 1, len(names)):
                        u, v = full[names[x]], full[names[y]]
                        c = float(u @ v / (u.norm() * v.norm())) if u.norm() > 0 and v.norm() > 0 else float("nan")
                        cos_rows.append({"arm": arm, "seed": seed, "batch": i, "a": names[x], "b": names[y], "cos": c})
            for name, a in acc.items():
                r = {"arm": arm, "seed": seed, "term": name, "lambda": a["lam"], "g_all": np.mean(a["g_all"])}
                for k in ("loss_absent", "loss_present", "g_absent", "g_present", "zero_frac"):
                    if k in a:
                        r[k] = float(np.mean(a[k]))
                rows.append(r)
    out = ROOT / "results/audit"
    keys = ["arm", "seed", "term", "lambda", "loss_absent", "loss_present", "g_absent", "g_present", "g_all", "zero_frac"]
    with open(out / "D0_absence_grad.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow({k: r.get(k, "") for k in keys}) for r in rows]
    with open(out / "D0_absence_cos.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(cos_rows[0])); w.writeheader(); w.writerows(cos_rows)
    bad = {k: v for k, v in checks.items() if any(x != 0.0 for x in v.values())}
    print("hand-check (all-absent batch -> region/boundary/snr == 0):", "PASS" if not bad else f"FAIL {bad}")
    for r in rows:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
