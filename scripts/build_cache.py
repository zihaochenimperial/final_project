#!/usr/bin/env python
"""Offline caches (the only writer of cache/). Two subcommands:

  python scripts/build_cache.py regions --index ...     # SDF / annulus / contour per mask (optional; dataset computes on the fly)
  python scripts/build_cache.py pidinet                 # arm C generic-edge maps for every train-split image

cache/<kind>/<version>/ -- a new code/weights version writes a new directory, never overwrites.
PiDiNet: vendored third_party/pidinet (table5_pidinet, carv4 + SA + dilation, converted), BSDS-trained,
input ImageNet-normalised 224x224 RIVAL10 image, output = fused sigmoid edge map stored as uint8 (0..255).
Only orig-train images (train/val/calib) are processed; test images are never touched.
"""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from _common import git, sha256_file  # noqa: E402

PIDINET_URL = "https://raw.githubusercontent.com/hellozhuo/pidinet/master/trained_models/table5_pidinet.pth"
PIDINET_SHA256 = "80860ac267258b5f27486e0ef152a211d0b08120f62aeb185a050acc30da486c"


def cmd_pidinet(a):
    import torch

    sys.path.insert(0, str(ROOT / "third_party/pidinet"))
    from models import pidinet_converted
    from models.convert_pidinet import convert_pidinet

    from warden.data.rival10 import Rival10
    from warden.data.splits import TestSetGuard, load_splits

    wdir = ROOT / "cache/weights"; wdir.mkdir(parents=True, exist_ok=True)
    wpath = wdir / "table5_pidinet.pth"
    if not wpath.exists():
        urllib.request.urlretrieve(PIDINET_URL, wpath)
    if sha256_file(wpath) != PIDINET_SHA256:
        raise SystemExit("PiDiNet weights sha256 mismatch")
    out = a.cache / "pidinet" / f"table5_{PIDINET_SHA256[:10]}"
    out.mkdir(parents=True, exist_ok=True)

    class Args:
        config, sa, dil = "carv4", True, True
    net = pidinet_converted(Args())
    sd = torch.load(wpath, map_location="cpu")["state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    net.load_state_dict(convert_pidinet(sd, "carv4"))
    net.eval()
    torch.set_num_threads(a.threads)

    splits = load_splits(str(ROOT / "splits/rival10_v1.json"))
    ds = Rival10(a.root)
    recs = [r for r in ds.records("train")]
    TestSetGuard(splits).check([r.id for r in recs])
    if a.limit:
        recs = recs[: a.limit]
    mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
    todo = [r for r in recs if not (out / f"{r.id}.npy").exists()]
    with torch.no_grad():
        for i in range(0, len(todo), a.batch):
            chunk = todo[i:i + a.batch]
            x = np.stack([((np.asarray(ds.image(r), np.float32) / 255 - mean) / std).transpose(2, 0, 1) for r in chunk])
            e = net(torch.from_numpy(x))[-1][:, 0].numpy()
            for r, m in zip(chunk, e):
                np.save(out / f"{r.id}.npy", np.round(m * 255).astype(np.uint8))
            if (i // a.batch) % 20 == 0:
                print(f"pidinet {i + len(chunk)}/{len(todo)}", flush=True)
    meta = {"weights": "table5_pidinet.pth", "sha256": PIDINET_SHA256, "config": "carv4+sa+dil (converted)",
            "n_images": len(list(out.glob('*.npy'))), "git": git("rev-parse", "HEAD")}
    (out / "META.json").write_text(json.dumps(meta, indent=1))
    print(f"edge cache: {out} ({meta['n_images']} maps); set data.edge_dir={out.relative_to(ROOT)}")


def cmd_regions(a):
    import csv

    from PIL import Image

    from warden.data import regions as R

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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("regions"); p1.add_argument("--index", required=True); p1.add_argument("--stride", type=int, default=16)
    p2 = sub.add_parser("pidinet"); p2.add_argument("--batch", type=int, default=16); p2.add_argument("--limit", type=int, default=0)
    p2.add_argument("--threads", type=int, default=4)
    for p in (p1, p2):
        p.add_argument("--cache", default=ROOT / "cache", type=Path)
        p.add_argument("--root", default=os.environ.get("WARDEN_DATA_ROOT", ROOT / "data/raw/rival10"))
    a = ap.parse_args()
    {"pidinet": cmd_pidinet, "regions": cmd_regions}[a.cmd](a)
