"""Training / validation engine shared by scripts/train.py and scripts/search.py (TASK-006).

Contract: every run writes results/runs/<run_id>.json with the fields fairness_check.py compares,
and never touches the test split (TestSetGuard in the dataset).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .data.dataset import RivalParts, load_same_class_groups
from .data.regions import annulus
from .data.splits import load_splits, split_hash
from .eval import EVAL_VERSION
from .eval import metrics as M
from .losses import build_losses
from .models import build_model

ROOT = Path(__file__).resolve().parents[2]


def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _resume_hash(cfg: dict) -> str:
    """Identity of a run for resuming: the full config minus test-only control keys."""
    return config_hash({k: v for k, v in cfg.items() if not k.startswith("_")})


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def make_loaders(cfg, splits, parts, groups):
    d = cfg["data"]
    common = dict(root=d["root"], splits=splits, parts=parts, same_class_groups=groups,
                  stride=cfg["model"].get("output_stride", 16), size=int(d.get("image_size", 224)),
                  g_cells=cfg["arm"].get("annulus", {}).get("g_cells", 1),
                  r_cells=cfg["arm"].get("annulus", {}).get("r_cells", 1),
                  edge_dir=d.get("edge_dir") if cfg["arm"].get("boundary", {}).get("target") == "pidinet_edge" else None,
                  perturb_px=cfg["arm"].get("boundary", {}).get("hausdorff_px", 0)
                  if cfg["arm"].get("boundary", {}).get("target") == "perturbed_contour" else 0,
                  **_plan_v3_targets(cfg["arm"]))
    tr = RivalParts(ids=splits["train"], train=True, crop_scale=tuple(cfg["train"]["aug"]["random_resized_crop"]), **common)
    va = RivalParts(ids=splits["val"], train=False, **common)
    if d.get("limit_train"):
        tr = Subset(tr, range(min(d["limit_train"], len(tr))))
    if d.get("limit_val"):
        va = Subset(va, range(min(d["limit_val"], len(va))))
    nw = d.get("num_workers", 4)
    # The train loader owns a generator that is re-seeded from (seed, epoch) at the start of every epoch and
    # its workers are re-created each epoch, so sample order and augmentation of epoch e depend only on
    # (seed, e): a run resumed at an epoch boundary sees exactly the data an uninterrupted run would, and arms
    # with the same seed see the same data (paired design). See docs/audit/D0_fairness.md.
    kw = dict(num_workers=nw, persistent_workers=False, collate_fn=_collate)
    return (DataLoader(tr, batch_size=cfg["train"]["batch_size"], shuffle=True, drop_last=True,
                       generator=torch.Generator(), **kw),
            DataLoader(va, batch_size=cfg["train"]["batch_size"], shuffle=False, **kw))


def _plan_v3_targets(arm: dict) -> dict:
    """Dataset options for the PLAN_v3 arms (inward band, misplaced contour, eroded region, pixel annulus)."""
    b = arm.get("boundary") or {}
    kw = {}
    if b.get("target") == "inward_band":
        kw.update(band_shift_px=float(b["shift_px"]), band_width_px=float(b.get("width_px", 2.0)),
                  band_clip=bool(b.get("clip", False)))
    if b.get("target") == "misplaced_contour":
        kw.update(misplace_px=int(b["misplace_px"]))
    if arm.get("region_erode_px"):
        kw.update(erode_px=float(arm["region_erode_px"]))
    for k in ("annulus_neg", "leakage_energy"):
        if (arm.get(k) or {}).get("enabled"):
            kw.update(ring_px=(float(arm[k]["g_px"]), float(arm[k]["w_px"])))
    return kw


def _train_prevalence(train_loader, parts):
    """Share of train images in which each part is labelled present (init of the presence bias, ADR-024)."""
    ds = train_loader.dataset
    base = ds.dataset if isinstance(ds, Subset) else ds
    idx = ds.indices if isinstance(ds, Subset) else range(len(base))
    from .data.rival10 import ALL_ATTRS
    cols = [ALL_ATTRS.index(p) for p in parts]
    lab = np.stack([np.asarray(base.ds.attr_labels(base.recs[i]))[cols] for i in idx]).astype(float)
    return [float(x) for x in lab.mean(0)]


def epoch_seed(seed: int, epoch: int) -> int:
    return int.from_bytes(hashlib.sha256(f"warden-data:{seed}:{epoch}".encode()).digest()[:8], "little")


def _collate(items):
    out = {}
    for k in items[0]:
        v = [it[k] for it in items]
        out[k] = torch.stack(v) if torch.is_tensor(v[0]) else (torch.tensor(v) if k == "label" else v)
    return out


def _to(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _flat_grad(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.sqrt(sum((x.float() ** 2).sum() for x in g if x is not None))


def calibrate_aux(model, losses, batch, target_ratio, shared_scale):
    """lambda_k = shared_scale * target_ratio * ||grad CE|| / ||grad L_k|| at step 0 (fairness rule)."""
    params = [p for p in model.parameters() if p.requires_grad]
    out = model(batch["image"])
    g_ce = _flat_grad(F.cross_entropy(out["logits"], batch["label"]), params)
    lam, ratio = {}, {}
    for name, L in losses.items():
        lk = L(out, batch)
        gk = _flat_grad(lk, params) if lk.requires_grad else torch.tensor(0.0)
        lam[name] = float(shared_scale * target_ratio * g_ce / gk) if gk > 0 else 0.0
        ratio[name] = float(lam[name] * gk / g_ce) if g_ce > 0 else float("nan")
    model.zero_grad(set_to_none=True)
    return lam, ratio


# ------------------------------------------------------------------ evaluation on val (never test)
def _gradcam(model, x, cls):
    feats = {}
    h = model.backbone.register_forward_hook(lambda m, i, o: feats.__setitem__("f", o[-1]))
    with torch.enable_grad():
        x = x.clone().requires_grad_(True)
        out = model(x)
        f = feats["f"]
        sel = out["logits"].gather(1, cls[:, None]).sum()
        g = torch.autograd.grad(sel, f)[0]
    h.remove()
    w = g.mean((2, 3), keepdim=True)
    return F.relu((w * f).sum(1)).detach()                          # (B, H, W)


@torch.no_grad()
def evaluate(model, loader, parts, dev, protocol):
    model.eval()
    g_px, r_px = protocol["annulus"]["g_px"], protocol["annulus"]["r_px"]
    correct = n = 0
    scores, labels, same, cal_scores = [], [], [], []
    sl = {p: [] for p in parts}
    for batch in loader:
        batch = _to(batch, dev)
        if model.concept is None:
            cam = _gradcam(model, batch["image"], batch["label"])
            Zbar = cam[:, None].expand(-1, len(parts), -1, -1)
            logits = model(batch["image"])["logits"]
            pres = None
        else:
            out = model(batch["image"])
            Zbar, logits, pres = out["Zbar"], out["logits"], out["presence"]
            if "presence_cal" in out:
                cal_scores.append(out["presence_cal"].float().cpu())
        correct += (logits.argmax(1) == batch["label"]).sum().item(); n += len(batch["label"])
        if pres is not None:
            scores.append(pres.cpu()); labels.append(batch["present"].cpu()); same.append(batch["same_class"].cpu())
        Zc, mk, pr = Zbar.cpu().numpy(), batch["mask224"].cpu().numpy(), batch["present"].cpu().numpy()
        for b in range(Zc.shape[0]):
            for pi, p in enumerate(parts):
                if pr[b, pi] and mk[b, pi].any() and not mk[b, pi].all():
                    A = M.readout(Zc[b, pi], mk.shape[-2:])
                    v = M.surround_leakage(A, mk[b, pi], annulus(mk[b, pi], g_px, r_px))
                    if v == v:
                        sl[p].append(v)
    res = {"top1": correct / max(n, 1),
           "sl": float(np.nanmean([np.mean(v) for v in sl.values() if v])) if any(sl.values()) else float("nan"),
           "sl_per_part": {p: float(np.mean(v)) if v else float("nan") for p, v in sl.items()}}
    if scores:
        s, y, sc = torch.cat(scores).numpy(), torch.cat(labels).numpy(), torch.cat(same).numpy()
        ap = {p: M.average_precision(s[:, i], y[:, i]) for i, p in enumerate(parts)}
        res["ap_per_part"] = ap
        res["ap"] = float(np.nanmean(list(ap.values())))
        fpr = {}
        for i, p in enumerate(parts):          # val-only selection proxy (threshold and FPR both on val)
            pos, neg = s[y[:, i] > 0, i], s[(y[:, i] == 0) & (sc[:, i] > 0), i]
            fpr[p] = M.fpr_at_tpr(pos, neg) if len(pos) and len(neg) else float("nan")
        res["fpr95_val"] = float(np.nanmean(list(fpr.values())))
        st = torch.from_numpy(s).float(); yt = torch.from_numpy(y).float()
        res["presence_bce_raw"] = float(F.binary_cross_entropy_with_logits(st, yt))
        res["presence_bce"] = (float(F.binary_cross_entropy_with_logits(torch.cat(cal_scores), yt)) if cal_scores
                               else res["presence_bce_raw"])   # ADR-027: calibrated probabilities when available
        prev = yt.mean(0).clamp(1e-6, 1 - 1e-6)                     # constant predictor at each part's val rate
        res["presence_bce_base_rate"] = float(F.binary_cross_entropy(prev.expand_as(yt), yt))
        res["fpr95_per_part"] = fpr
    model.train()
    return res


# ------------------------------------------------------------------ main loop
def run(cfg: dict) -> dict:
    t0 = time.time()
    seed_all(cfg["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "auto") != "cpu" else "cpu")
    splits = load_splits(str(ROOT / cfg["split_file"]))
    s_hash = split_hash(splits)
    if cfg.get("expect_split_hash") and cfg["expect_split_hash"] != s_hash:
        raise RuntimeError("split hash mismatch")
    parts = list(cfg["data"]["parts"])
    groups = load_same_class_groups(ROOT / cfg["data"]["same_class_groups"])
    train_loader, val_loader = make_loaders(cfg, splits, parts, groups)
    arm = cfg["arm"]
    if (cfg["concept"].get("presence_head") in ("affine", "bias") or cfg["concept"].get("presence_calibrator")) \
            and cfg["concept"].get("presence_prior") is None:
        cfg["concept"]["presence_prior"] = _train_prevalence(train_loader, parts)
    model = build_model(cfg["model"], arm, len(parts), cfg["concept"]).to(dev)
    losses = {k: v.to(dev) for k, v in build_losses(arm, len(parts)).items()}
    tr = cfg["train"]
    opt = torch.optim.SGD(model.param_groups(tr["lr_backbone"], tr["lr_head"]), momentum=tr["momentum"],
                          weight_decay=tr["weight_decay"])
    steps = tr["epochs"] * len(train_loader)
    if tr.get("max_steps"):
        steps = min(steps, tr["max_steps"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    use_amp = tr.get("amp", True) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    run_id = cfg.get("run_id") or f"{arm['name']}_{cfg['model']['name']}_s{cfg['seed']}_{config_hash(cfg)}"
    out_dir = ROOT / cfg.get("results_dir", "results/runs")
    if cfg.get("skip_if_done", True) and (out_dir / f"{run_id}.json").exists():
        print(f"[resume] {run_id} already finished -> skip")
        return json.loads((out_dir / f"{run_id}.json").read_text())

    lam, ratio, step, hist = {}, {}, 0, []
    pos_pixels, epoch, epoch_log, resumed, elapsed0 = 0, 0, [], [], 0.0
    state_path = ROOT / cfg.get("resume_dir", "checkpoints/resume") / run_id / "state.pt"
    if cfg.get("resume", True) and state_path.exists():
        st = torch.load(state_path, map_location=dev, weights_only=False)
        if st["resume_hash"] != _resume_hash(cfg):
            raise RuntimeError(f"resume state {state_path} was written by a different config")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        for k, L in losses.items():
            L.load_state_dict(st["losses"][k])
        lam, ratio, step, hist = st["lam"], st["ratio"], st["step"], st["hist"]
        pos_pixels, epoch, epoch_log, elapsed0 = st["pos_pixels"], st["epoch"], st["epoch_log"], st["elapsed"]
        resumed = st["resumed"] + [step]
        _set_rng(st["rng"])
        print(f"[resume] {run_id}: continuing at epoch {epoch}, step {step}")
    wb = _wandb(cfg, run_id)
    tb = _tensorboard(cfg, run_id, purge_step=step if resumed else None)

    model.train()
    done = step >= steps
    while not done:
        t_ep = time.time()
        train_loader.generator.manual_seed(epoch_seed(cfg["seed"], epoch))
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        for batch in train_loader:
            batch = _to(batch, dev)
            if step == 0 and losses:
                lam, ratio = calibrate_aux(model, losses, batch, cfg["aux_grad_calibration"]["target_ratio"],
                                           cfg["aux_grad_calibration"].get("shared_scale", 1.0))
            with torch.autocast(dev.type, enabled=use_amp):
                out = model(batch["image"])
                l_ce = F.cross_entropy(out["logits"], batch["label"])
                parts_l = {k: L(out, batch) for k, L in losses.items()}
                loss = l_ce + sum(lam.get(k, 0.0) * v for k, v in parts_l.items())
                if "presence_cal" in out:          # ADR-027: trains only the calibrator (stop-gradient input)
                    loss = loss + F.binary_cross_entropy_with_logits(out["presence_cal"].float(), batch["present"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            if "boundary" in losses:
                pos_pixels += losses["boundary"].last_pos_pixels
            if step % cfg.get("log_every", 50) == 0:
                rec = {"step": step, "loss": loss.item(), "ce": l_ce.item(), **{k: v.item() for k, v in parts_l.items()}}
                hist.append(rec)
                if wb:
                    wb.log(rec, step=step)
                if tb:
                    for k, v in rec.items():
                        if k != "step":
                            tb.add_scalar(f"train/{k}", v, step)
                    tb.add_scalar("train/lr_head", opt.param_groups[-1]["lr"], step)
                print(json.dumps(rec))
            step += 1
            if step >= steps:
                done = True
                break
        if done:
            break
        # ---- end of a full epoch: log, then save resume state atomically (loses at most one epoch)
        epoch += 1
        rec = {"epoch": epoch, "step": step, "seconds": time.time() - t_ep,
               "peak_mem_gb": torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else None}
        epoch_log.append(rec)
        print(json.dumps(rec))
        if tb:
            tb.add_scalar("time/epoch_seconds", rec["seconds"], step)
            if rec["peak_mem_gb"] is not None:
                tb.add_scalar("gpu/peak_mem_gb", rec["peak_mem_gb"], step)
            tb.flush()
        if cfg.get("resume", True):
            _save_state(state_path, {
                "resume_hash": _resume_hash(cfg), "model": model.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                "losses": {k: L.state_dict() for k, L in losses.items()},
                "lam": lam, "ratio": ratio, "step": step, "hist": hist, "pos_pixels": pos_pixels,
                "epoch": epoch, "epoch_log": epoch_log, "resumed": resumed,
                "elapsed": elapsed0 + time.time() - t0, "rng": _get_rng()})
        if cfg.get("_stop_after_epochs") and epoch >= cfg["_stop_after_epochs"]:   # test hook: simulate a crash
            return {"interrupted": True, "epoch": epoch, "step": step}

    protocol = _load_yaml(ROOT / cfg["eval_protocol"])
    val = evaluate(model, val_loader, parts, dev, protocol)
    summary = {
        "run_id": run_id, "arm": arm["name"], "backbone": cfg["model"]["name"], "seed": cfg["seed"],
        "seed_list": cfg.get("seed_list", [cfg["seed"]]), "split_hash": s_hash, "eval_version": EVAL_VERSION,
        "git_sha": _git_sha(), "config_hash": config_hash(cfg),
        "n_params": sum(p.numel() for p in model.parameters()), "train_steps": step,
        "epochs": tr["epochs"], "batch_size": tr["batch_size"], "n_search_trials": cfg.get("n_search_trials", 0),
        "lambdas": lam, "aux_grad_ratio": float(np.mean(list(ratio.values()))) if ratio else None,
        "aux_grad_ratio_per_term": ratio, "boundary_pos_pixels": pos_pixels or None,
        "parts": parts, "val": val, "device": dev.type, "wall_seconds": elapsed0 + time.time() - t0,
        "wandb_id": getattr(wb, "id", None), "history": hist,
        "epoch_log": epoch_log, "resumed_at_steps": resumed,
        "torch": torch.__version__, "cuda": torch.version.cuda,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run_id}.json").write_text(json.dumps(summary, indent=1, default=float))
    if tb:
        for k in ("top1", "sl", "ap", "fpr95_val"):
            if isinstance(val.get(k), float):
                tb.add_scalar(f"val/{k}", val[k], step)
        for p, v in (val.get("sl_per_part") or {}).items():
            if v == v:
                tb.add_scalar(f"val_sl_per_part/{p}", v, step)
        tb.close()
    if state_path.exists():
        state_path.unlink()          # finished: the summary JSON now marks the run as done
    if cfg.get("save_checkpoint", True):
        ck = ROOT / "checkpoints"; ck.mkdir(exist_ok=True)
        torch.save({"model": model.state_dict(), "cfg": cfg}, ck / f"{run_id}.pt")
    if wb:
        wb.summary.update({"val/" + k: v for k, v in val.items() if isinstance(v, float)}); wb.finish()
    return summary


def _get_rng():
    return {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng(r):
    random.setstate(r["py"]); np.random.set_state(r["np"]); torch.set_rng_state(r["torch"].cpu())
    if r.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in r["cuda"]])


def _save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)                # atomic: a crash mid-save never corrupts the last good state


def _tensorboard(cfg, run_id, purge_step=None):
    if not cfg.get("tensorboard", True):
        return None
    from torch.utils.tensorboard import SummaryWriter
    return SummaryWriter(log_dir=str(ROOT / cfg.get("tb_dir", "tb") / run_id), purge_step=purge_step)


def _load_yaml(p):
    import yaml
    return yaml.safe_load(Path(p).read_text())


def _wandb(cfg, run_id):
    w = cfg.get("wandb", {})
    if w.get("mode", "disabled") == "disabled":
        return None
    import wandb
    return wandb.init(project=w.get("project", "warden"), entity=w.get("entity"), group=cfg["arm"]["name"],
                      name=run_id, mode=w["mode"], config=cfg,
                      tags=[f"phase{cfg.get('phase', 0)}", cfg["model"]["name"], f"seed{cfg['seed']}"])
