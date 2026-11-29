#!/usr/bin/env python
"""Absence label audit by a blind AI annotator + author spot-check (chat-side instruction, 2026-11-29).

  prepare    copy the 100 sheet items to results/audit/local/absence_vlm/items/<random code>.jpg (no original file
             name, score or group) + items/manifest.json {code: {part, definition}}; the code->item key is written
             OUTSIDE that folder (results/audit/local/absence_vlm/key.json)
  merge      read items/labels.json written by the annotator -> results/audit/absence_blind_sheet.csv
             (columns label, reason, annotator = vlm-subagent)
  spotcheck  stratified 20 items (10 high-score, 10 random) -> local page + results/audit/absence_spotcheck.csv for the
             author to label BLIND (the AI label is not shown)
  agreement  author vs AI on the 20 items; < 85 % -> the whole sheet goes to the author
Images stay local (git-ignored): the RIVAL10 licence forbids redistribution.
Part definitions below are written for this audit (RIVAL10 ships attribute names only).
"""
import csv
import json
import secrets
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "results/audit/local"
VLM = LOCAL / "absence_vlm"
ITEMS = VLM / "items"
SHEET = ROOT / "results/audit/absence_blind_sheet.csv"
SPOT = ROOT / "results/audit/absence_spotcheck.csv"
LABELS = ["visible-region-part-absent", "occluded", "missed-annotation", "undeterminable"]
LABEL_ZH = {"visible-region-part-absent": "可见（该区域可见，部件确实不在 → 缺席标签正确）",
            "occluded": "被遮挡（部件应在但被遮挡、截出画面或角度看不到）",
            "missed-annotation": "漏标（部件其实清楚存在）",
            "undeterminable": "不可判"}
DEFINITIONS = {
    "long-snout": "an elongated muzzle/snout projecting forward from the face (e.g. dog, horse, zebra, deer/gazelle)",
    "wings": "wings of a bird or of an aircraft",
    "wheels": "wheels/tyres of a vehicle (car, truck, van)",
    "text": "letters, words or numbers printed or painted on the object (e.g. on a truck, ship hull, plane)",
    "horns": "horns or antlers on an animal's head",
    "ears": "external ears of an animal (any shape)",
    "colored-eyes": "eyes whose coloured iris is clearly visible (not just dark or closed eyes)",
    "tail": "the tail of an animal",
    "mane": "a mane: long hair growing along the neck (e.g. horse, zebra, lion)",
}


def prepare():
    sheet = list(csv.DictReader(open(SHEET)))
    old_key = {r["item"]: r for r in json.load(open(LOCAL / "absence_blind/key.json"))}
    if ITEMS.exists():
        shutil.rmtree(ITEMS)
    ITEMS.mkdir(parents=True)
    manifest, key = {}, {}
    for r in sheet:
        code = secrets.token_hex(4)
        while code in key:
            code = secrets.token_hex(4)
        src = LOCAL / "absence_blind" / f"{int(r['item']):03d}.jpg"
        shutil.copy(src, ITEMS / f"{code}.jpg")
        manifest[code] = {"part": r["part"], "definition": DEFINITIONS[r["part"]]}
        key[code] = {"item": int(r["item"]), "group": old_key[str(int(r["item"]))]["group"] if str(int(r["item"])) in old_key
                     else old_key[int(r["item"])]["group"]}
    order = list(manifest)
    np.random.default_rng(int.from_bytes(secrets.token_bytes(4), "little")).shuffle(order)
    (ITEMS / "manifest.json").write_text(json.dumps({c: manifest[c] for c in order}, indent=1))
    (VLM / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(manifest)} items in {ITEMS}")


def merge():
    labels = json.load(open(ITEMS / "labels.json"))
    key = json.load(open(VLM / "key.json"))
    by_item = {key[c]["item"]: v for c, v in labels.items()}
    rows = list(csv.DictReader(open(SHEET)))
    bad = [c for c, v in labels.items() if v.get("label") not in LABELS]
    assert not bad and len(by_item) == len(rows), (bad, len(by_item))
    out = []
    for r in rows:
        v = by_item[int(r["item"])]
        out.append({"item": r["item"], "image_id": r["image_id"], "class": r["class"], "part": r["part"],
                    "label": v["label"], "reason": v.get("reason", ""), "annotator": "vlm-subagent", "note": r.get("note", "")})
    with open(SHEET, "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
    print("merged", len(out))


def spotcheck(seed=7):
    key = {v["item"]: v["group"] for v in json.load(open(VLM / "key.json")).values()}
    rows = list(csv.DictReader(open(SHEET)))
    rng = np.random.default_rng(seed)
    pick = []
    for g in ("high", "random"):
        ids = [r["item"] for r in rows if key[int(r["item"])] == g]
        pick += sorted(rng.choice(ids, size=10, replace=False).tolist(), key=int)
    rng.shuffle(pick)
    by = {r["item"]: r for r in rows}
    d = LOCAL / "absence_spotcheck"; d.mkdir(parents=True, exist_ok=True)
    html = ["<html><head><meta charset='utf-8'><title>Absence spot-check</title><style>body{font-family:sans-serif}"
            ".it{display:inline-block;margin:10px;width:320px;vertical-align:top}img{width:320px}</style></head><body>",
            "<h2>抽查 20 张：部件是否存在？（盲标，不显示 AI 的答案）</h2><p>每张图写一个标签到 "
            "<b>results/audit/absence_spotcheck.csv</b> 的 <code>author_label</code> 列：</p><ul>"]
    html += [f"<li><code>{k}</code> = {v}</li>" for k, v in LABEL_ZH.items()] + ["</ul>"]
    out = []
    for n, it in enumerate(pick, 1):
        r = by[it]
        shutil.copy(LOCAL / "absence_blind" / f"{int(it):03d}.jpg", d / f"s{n:02d}.jpg")
        html.append(f"<div class='it'><img src='s{n:02d}.jpg'><br><b>S{n:02d}</b> part: <b>{r['part']}</b><br>"
                    f"<small>{DEFINITIONS[r['part']]}</small></div>")
        out.append({"spot": f"S{n:02d}", "item": it, "part": r["part"], "author_label": ""})
    (d / "index.html").write_text("\n".join(html + ["</body></html>"]))
    with open(SPOT, "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
    print("spot-check page:", d / "index.html")


def agreement():
    ai = {r["item"]: r["label"] for r in csv.DictReader(open(SHEET))}
    rows = [r for r in csv.DictReader(open(SPOT)) if r["author_label"].strip()]
    agree = sum(r["author_label"].strip() == ai[r["item"]] for r in rows)
    rate = agree / len(rows) if rows else float("nan")
    res = {"n_labelled_by_author": len(rows), "agree": agree, "rate": rate, "threshold": 0.85,
           "decision": "keep AI labels" if rows and len(rows) == 20 and rate >= 0.85 else
           ("author must label the whole sheet" if rows and len(rows) == 20 else "incomplete")}
    (ROOT / "results/audit/absence_spotcheck_agreement.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    {"prepare": prepare, "merge": merge, "spotcheck": spotcheck, "agreement": agreement}[sys.argv[1]]()
