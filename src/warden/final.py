"""Final (test-split) evaluation logic used by scripts/final_eval.py (TASK-010).

collect() turns a model + loader into per-image records; summarize() is pure and is what
the tests exercise with synthetic records (the real test split is never read by tests).

Decision rules (protocol_v1):
  * FPR@95: threshold on the presence logit from VAL positives; FPR on TEST same-class absent images.
  * Conformal: score S = max_u Zbar_p; thresholds from CALIB same-class absent images
    (split / Mondrian (part, class) / calibration-conditional PAC with delta); report empirical
    FPR on TEST same-class absent images and TPR on TEST present images.
"""
from __future__ import annotations

import numpy as np
import torch

from .conformal import calibration_conditional_threshold, conformal_threshold, min_calibration_size
from .conformal.split import mondrian_thresholds
from .data.regions import annulus
from .eval import EVAL_VERSION
from .eval import metrics as M


def _loc_metrics(Zmap, m, protocol):
    g_px, r_px = protocol["annulus"]["g_px"], protocol["annulus"]["r_px"]
    A = M.readout(Zmap, m.shape)
    return dict(sl=M.surround_leakage(A, m, annulus(m, g_px, r_px)), sl_g0=M.surround_leakage(A, m, annulus(m, 0, r_px)),
                eim=M.energy_in_mask(A, m), iou_q=M.iou_at_q(A, m),
                pointing=float(M.pointing_game(A, m, protocol["pointing_game_tol_px"])),
                bf=M.boundary_f_score(M.top_fraction_binarize(A, m.mean()), m, protocol["boundary_f_tol_px"]),
                **{f"slcbm_{k}": v for k, v in M.slcbm_soft_metrics(A, m).items()})


def collect_p0(model, loader, parts, dev, protocol):
    """P0 (plain ResNet): Grad-CAM of the TRUE class used as the localisation map for every present part
    (the 'beat a plain ResNet' reference for SL; P0 has no presence logits, so no AP / FPR)."""
    from .engine import _gradcam

    model.eval()
    recs = []
    for batch in loader:
        x, y = batch["image"].to(dev), batch["label"].to(dev)
        cam = _gradcam(model, x, y).cpu().numpy()
        with torch.no_grad():
            pred = model(x)["logits"].argmax(1).cpu().numpy()
        for b in range(len(x)):
            r = {"id": batch["id"][b], "label": int(batch["label"][b]), "pred": int(pred[b]), "parts": {}}
            for pi, p in enumerate(parts):
                m = batch["mask224"][b, pi].numpy()
                d = {"present": int(batch["present"][b, pi])}
                if d["present"] and m.any() and not m.all():
                    d.update(_loc_metrics(cam[b], m, protocol))
                r["parts"][p] = d
            recs.append(r)
    return recs


LOC_KEYS = ("sl", "sl_g0", "eim", "iou_q", "pointing", "bf", "slcbm_iou", "slcbm_dice", "slcbm_prec_iou")


def summarize_localization(test, parts):
    out = {"eval_version": EVAL_VERSION, "n_test": len(test),
           "top1": float(np.mean([r["pred"] == r["label"] for r in test])) if test else float("nan"), "parts": {}}
    for p in parts:
        res = {}
        for k in LOC_KEYS:
            v = [r["parts"][p][k] for r in test if k in r["parts"][p] and r["parts"][p][k] == r["parts"][p][k]]
            res[k] = float(np.mean(v)) if v else float("nan")
        out["parts"][p] = res
    for k in LOC_KEYS:
        vals = [out["parts"][p].get(k, float("nan")) for p in parts]
        vals = [v for v in vals if v == v]
        out[f"macro_{k}"] = float(np.mean(vals)) if vals else float("nan")
    return out


@torch.no_grad()
def collect(model, loader, parts, dev, protocol, localization=True):
    model.eval()
    recs = []
    for batch in loader:
        x = batch["image"].to(dev)
        out = model(x)
        Zb = out["Zbar"].float().cpu().numpy()
        pres = out["presence"].float().cpu().numpy()
        pred = out["logits"].argmax(1).cpu().numpy()
        for b in range(len(x)):
            r = {"id": batch["id"][b], "label": int(batch["label"][b]), "pred": int(pred[b]), "parts": {}}
            for pi, p in enumerate(parts):
                d = {"present": int(batch["present"][b, pi]), "same_class": int(batch["same_class"][b, pi]),
                     "logit": float(pres[b, pi]), "max_z": float(Zb[b, pi].max())}
                m = batch["mask224"][b, pi].numpy()
                if localization and d["present"] and m.any() and not m.all():
                    d.update(_loc_metrics(Zb[b, pi], m, protocol))
                    d["mppo_hit"] = {k: M.mppo_hit(M.readout(Zb[b, ki], m.shape), m) for ki, k in enumerate(parts)}
                r["parts"][p] = d
            recs.append(r)
    return recs


def _col(recs, p, key, cond=lambda d: True):
    return np.array([r["parts"][p][key] for r in recs if cond(r["parts"][p])], float)


def summarize(val, calib, test, parts, protocol, classes_of=None):
    """Pure function over per-image records -> results dict (per part + macro)."""
    alphas, delta = protocol["conformal_alphas"], protocol.get("conformal_delta", 0.1)
    out = {"eval_version": EVAL_VERSION, "n_test": len(test),
           "top1": float(np.mean([r["pred"] == r["label"] for r in test])) if test else float("nan"), "parts": {}}
    is_pos = lambda d: d["present"] == 1          # noqa: E731
    is_null = lambda d: d["present"] == 0 and d["same_class"] == 1   # noqa: E731
    for p in parts:
        res = {}
        y = _col(test, p, "present"); s = _col(test, p, "logit")
        res["ap"] = M.average_precision(s, y); res["auroc"] = M.auroc(s, y)
        thr = M.threshold_at_tpr(_col(val, p, "logit", is_pos), protocol["fpr_tpr"])
        res["fpr95_same_class"] = M.fpr_at_threshold(_col(test, p, "logit", is_null), thr)
        res["n_test_same_class_absent"] = int(len(_col(test, p, "logit", is_null)))
        res["arr"] = M.absence_response_ratio(_col(test, p, "max_z", is_null), _col(test, p, "max_z", is_pos))
        for k in ("sl", "sl_g0", "eim", "iou_q", "pointing", "bf", "slcbm_iou", "slcbm_dice", "slcbm_prec_iou"):
            v = [r["parts"][p][k] for r in test if k in r["parts"][p] and r["parts"][p][k] == r["parts"][p][k]]
            res[k] = float(np.mean(v)) if v else float("nan")
        cal_null = _col(calib, p, "max_z", is_null)
        t_null, t_pos = _col(test, p, "max_z", is_null), _col(test, p, "max_z", is_pos)
        res["n_calib_null"] = len(cal_null)
        conf = {}
        for a in alphas:
            c = {"alpha": a}
            if len(cal_null) >= min_calibration_size(a):
                tau = conformal_threshold(cal_null, a)
                c.update(tau=tau, fpr=float((t_null > tau).mean()) if len(t_null) else float("nan"),
                         tpr=float((t_pos > tau).mean()) if len(t_pos) else float("nan"),
                         se=float(np.sqrt(a * (1 - a) / max(len(t_null), 1))))
                c["within_bound"] = bool(c["fpr"] <= a + 2 * c["se"]) if len(t_null) else None
                try:
                    tpac = calibration_conditional_threshold(cal_null, a, delta)
                    c["pac_tau"] = tpac; c["pac_fpr"] = float((t_null > tpac).mean()) if len(t_null) else float("nan")
                except ValueError:
                    c["pac_tau"] = None
            else:
                c["skipped"] = f"n_calib_null={len(cal_null)} < {min_calibration_size(a)}"
            if classes_of is not None:                                        # Mondrian (part, class)
                cal_groups = [classes_of[r["id"]] for r in calib if is_null(r["parts"][p])]
                mt = mondrian_thresholds(cal_null, cal_groups, a,
                                         fallback_scores=cal_null if len(cal_null) >= min_calibration_size(a) else None)
                hits, n = 0, 0
                for r in test:
                    d = r["parts"][p]
                    g = classes_of.get(r["id"])
                    if is_null(d) and g in mt and mt[g]["tau"] is not None:
                        hits += d["max_z"] > mt[g]["tau"]; n += 1
                c["mondrian_fpr"] = hits / n if n else float("nan")
                c["mondrian_groups"] = {str(k): {kk: vv for kk, vv in v.items()} for k, v in mt.items()}
            conf[str(a)] = c
        res["conformal"] = conf
        # MPPO: k*_p = argmax_k AP_val(logit_k, present_p); hit rate of k* on TEST images where p is present
        yv = _col(val, p, "present")
        if len(val) and yv.sum() > 0:
            aps = {k: M.average_precision(np.array([r["parts"][k]["logit"] for r in val]), yv) for k in parts}
            kstar = max(aps, key=lambda k: -1 if aps[k] != aps[k] else aps[k])
            hits = [r["parts"][p]["mppo_hit"][kstar] for r in test if "mppo_hit" in r["parts"][p]]
            res["mppo_kstar"] = kstar
            res["mppo"] = float(np.mean(hits)) if hits else float("nan")
        out["parts"][p] = res
    for k in ("ap", "fpr95_same_class", "sl", "eim", "iou_q", "pointing", "bf", "slcbm_iou", "slcbm_prec_iou", "arr", "mppo"):
        vals = [out["parts"][p].get(k, float("nan")) for p in parts]
        vals = [v for v in vals if v == v]
        out[f"macro_{k}"] = float(np.mean(vals)) if vals else float("nan")
    return out
