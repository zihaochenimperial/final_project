#!/usr/bin/env python
"""Offline cache of SDF / annulus / contour per mask (only writer of cache/).

cache/<kind>/<mask_hash>_<code_version>/  -- a new code version writes a new directory, never overwrites.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from _common import git, sha256_file  # noqa: E402
from warden.data import regions as R  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--cache", default=ROOT / "cache", type=Path)
    ap.add_argument("--stride", type=int, default=16)
    a = ap.parse_args()
    code_version = sha256_file(ROOT / "src/warden/data/regions.py")[:10]
    manifest = {"code_version": code_version, "git": git("rev-parse", "HEAD"), "entries": {}}
    with open(a.index) as f:
        for row in csv.DictReader(f):
            if row["present"] != "1" or not row["mask_path"]:
                continue
            mh = sha256_file(Path(row["mask_path"]))[:16]
            d = a.cache / "regions" / f"{mh}_{code_version}"
            if not (d / "regions.npz").exists():
                d.mkdir(parents=True, exist_ok=True)
                m = np.array(Image.open(row["mask_path"]).convert("L")) > 127
                phi = R.signed_distance(m)
                fr = R.feature_regions(m, a.stride)
                np.savez_compressed(d / "regions.npz", phi=phi.astype(np.float32),
                                    contour=R.contour_band(m, 2, phi), I=fr["I"], O=fr["O"], B=fr["B"],
                                    frac=fr["frac"].astype(np.float32), eta=fr["eta"])
            manifest["entries"][f"{row['id']}|{row['part']}"] = str(d.relative_to(a.cache))
    (a.cache / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    print(f"cached {len(manifest['entries'])} masks, code_version={code_version}")
    print("PiDiNet edges for arm C: TODO (TASK-007), written to cache/pidinet/<image_hash>_<version>/")
