"""Frozen split generation, hashing and the test-set guard (EXPERIMENT_PLAN §12)."""
from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict

import numpy as np

CONFIRM_ENV = "WARDEN_CONFIRM_TEST"


def make_splits(train_ids, train_labels, test_ids, fractions=(0.8, 0.1, 0.1), seed=0) -> dict:
    """Stratified train/val/calib split of the RIVAL10 training set; test untouched."""
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    if len(train_ids) != len(train_labels):
        raise ValueError("ids/labels length mismatch")
    by_class = defaultdict(list)
    for i, y in zip(train_ids, train_labels):
        by_class[y].append(i)
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "calib": []}
    for y in sorted(by_class):
        ids = sorted(by_class[y])
        rng.shuffle(ids)
        n = len(ids)
        n_val = int(round(fractions[1] * n))
        n_cal = int(round(fractions[2] * n))
        out["val"] += ids[:n_val]
        out["calib"] += ids[n_val:n_val + n_cal]
        out["train"] += ids[n_val + n_cal:]
    out = {k: sorted(v) for k, v in out.items()}
    out["test"] = sorted(test_ids)
    check_disjoint(out)
    return out


def check_disjoint(splits: dict) -> None:
    seen = {}
    for name, ids in splits.items():
        if name.startswith("_"):
            continue
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate ids inside split {name}")
        for i in ids:
            if i in seen:
                raise ValueError(f"id {i!r} in both {seen[i]} and {name}")
            seen[i] = name


def canonical_json(splits: dict) -> str:
    body = {k: splits[k] for k in sorted(splits) if not k.startswith("_")}
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


def split_hash(splits: dict) -> str:
    return hashlib.sha256(canonical_json(splits).encode()).hexdigest()


def load_splits(path: str) -> dict:
    with open(path) as f:
        s = json.load(f)
    check_disjoint(s)
    meta = s.get("_meta", {})
    if "sha256" in meta and meta["sha256"] != split_hash(s):
        raise RuntimeError(f"split hash mismatch for {path}: file was modified")
    return s


class TestSetGuard:
    __test__ = False  # not a pytest class

    """Raise if any test id reaches code that is not scripts/final_eval.py."""

    def __init__(self, splits: dict):
        self.test = set(splits.get("test", []))

    def check(self, ids) -> None:
        if os.environ.get(CONFIRM_ENV) == "1":
            return
        leaked = self.test.intersection(ids)
        if leaked:
            raise PermissionError(
                f"{len(leaked)} test ids requested outside final_eval.py "
                f"(e.g. {sorted(leaked)[:3]}). Test access is human-only."
            )
