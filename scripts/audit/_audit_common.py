"""Shared helpers for the Pilot Audit Gate scripts (PLAN_v3 §10). Read-only: val/train ids only, never test.

Everything is built through the same code paths the pilot used (warden.engine.make_loaders,
warden.models.build_model, the config stored inside each checkpoint), so the audit inspects what was
actually trained, not a re-implementation.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from warden.data.dataset import RivalParts, load_same_class_groups  # noqa: E402
from warden.data.splits import TestSetGuard, load_splits  # noqa: E402
from warden.engine import _collate  # noqa: E402
from warden.models import build_model  # noqa: E402

PILOT = Path(os.environ.get("WARDEN_PILOT_DIR", ROOT.parent / "warden-pilot"))   # worktree of vibe/IDEA-005
RUN_IDS = {(arm, s): f"PILOT5_{arm}_r18_s{s}" for arm in ("a", "b", "warden") for s in (0, 1)}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def data_root():
    return os.environ.get("WARDEN_DATA_ROOT", str(ROOT / "data/raw/rival10"))


def load_ckpt(arm, seed, device="cpu"):
    ck = torch.load(ROOT / "checkpoints" / f"{RUN_IDS[arm, seed]}.pt", map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg["model"], cfg["arm"], len(cfg["data"]["parts"]), cfg["concept"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg


def pilot_summary(arm, seed):
    return json.loads((PILOT / "results/vibe/IDEA-005/runs" / f"{RUN_IDS[arm, seed]}.json").read_text())


def val_dataset(cfg, split="val", train=False):
    """Dataset over val (default) exactly as engine.make_loaders builds it, no augmentation."""
    splits = load_splits(str(ROOT / cfg["split_file"]))
    ids = splits[split]
    TestSetGuard(splits).check(ids)
    groups = load_same_class_groups(ROOT / cfg["data"]["same_class_groups"])
    arm = cfg["arm"]
    b = arm.get("boundary") or {}
    return RivalParts(root=data_root(), ids=ids, splits=splits, parts=list(cfg["data"]["parts"]),
                      same_class_groups=groups, train=train, stride=cfg["model"].get("output_stride", 16),
                      g_cells=arm.get("annulus", {}).get("g_cells", 1), r_cells=arm.get("annulus", {}).get("r_cells", 1),
                      edge_dir=cfg["data"].get("edge_dir") if b.get("target") == "pidinet_edge" else None)


def loader(ds, batch_size=64, workers=8):
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                                       collate_fn=_collate)


def to_dev(batch, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def denorm(img_t):
    x = img_t.permute(1, 2, 0).cpu().numpy() * STD + MEAN
    return np.clip(x, 0, 1)
