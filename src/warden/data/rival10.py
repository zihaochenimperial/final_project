"""RIVAL10 adapter (TASK-001).

Layout after unzipping rival10.zip (Box):
    RIVAL10/{train,test}/ordinary/<id>.JPEG
                                 <id>_attr_labels.npy   (2, 18): row0 = present, row1 = changed (aug only)
                                 <id>_attr_dict.pkl     {attr: base64 PNG mask at original resolution}
                                 <id>_merged_mask.JPEG
    RIVAL10/meta/{label_mappings.json, wnid_to_class.json, train_test_split_by_url.json}

Mask decoding reproduces the official LocalRIVAL10.save_uri_as_img exactly:
mask pixels -> uint8 {0,1} -> PIL default resize to 224x224 -> nonzero = 1.
"""
from __future__ import annotations

import io
import json
import pickle
from binascii import a2b_base64
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ALL_ATTRS = ['long-snout', 'wings', 'wheels', 'text', 'horns', 'floppy-ears',
             'ears', 'colored-eyes', 'tail', 'mane', 'beak', 'hairy',
             'metallic', 'rectangular', 'wet', 'long', 'tall', 'patterned']
WHOLE_OBJECT_ATTRS = ['hairy', 'metallic', 'rectangular', 'wet', 'long', 'tall', 'patterned']
LOCAL_PARTS = [a for a in ALL_ATTRS if a not in WHOLE_OBJECT_ATTRS]   # 11 local parts
CLASSES = ['truck', 'car', 'plane', 'ship', 'cat', 'dog', 'equine', 'deer', 'frog', 'bird']
IMAGE_SIZE = 224


@dataclass(frozen=True)
class Record:
    id: str
    orig_split: str          # 'train' | 'test' (official)
    cls: str
    label: int
    img_path: Path
    labels_path: Path
    mask_dict_path: Path


class Rival10:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        meta = self.root / "meta"
        self.label_mappings = json.loads((meta / "label_mappings.json").read_text())
        self.wnid_to_class = json.loads((meta / "wnid_to_class.json").read_text())

    def class_of(self, image_id: str) -> tuple[str, int]:
        wnid = image_id.split("_")[0]
        name, label = self.label_mappings[self.wnid_to_class[wnid]]
        return name, int(label)

    def records(self, orig_split: str):
        d = self.root / orig_split / "ordinary"
        for p in sorted(d.glob("*.JPEG")):
            if p.name.endswith("_merged_mask.JPEG"):
                continue
            iid = p.stem
            cls, lab = self.class_of(iid)
            yield Record(iid, orig_split, cls, lab, p, d / f"{iid}_attr_labels.npy", d / f"{iid}_attr_dict.pkl")

    @staticmethod
    def attr_labels(rec: Record) -> np.ndarray:
        return np.load(rec.labels_path)[0].astype(np.int64)

    @staticmethod
    def mask_dict_raw(rec: Record) -> dict:
        try:
            with open(rec.mask_dict_path, "rb") as f:
                return pickle.load(f)
        except (FileNotFoundError, EOFError, pickle.UnpicklingError):
            return {}

    def part_masks(self, rec: Record, parts=LOCAL_PARTS) -> dict[str, np.ndarray]:
        raw = self.mask_dict_raw(rec)
        return {a: decode_mask(raw[a]) for a in parts if a in raw}

    def object_mask(self, rec: Record) -> np.ndarray | None:
        raw = self.mask_dict_raw(rec)
        return decode_mask(raw["entire-object"]) if "entire-object" in raw else None

    @staticmethod
    def image(rec: Record) -> Image.Image:
        return Image.open(rec.img_path).convert("RGB")


def _mask_pixels(uri: str) -> np.ndarray:
    """Binary {0,1} mask at original resolution (what np.uint8(mpimg.imread(...)) keeps)."""
    im = Image.open(io.BytesIO(a2b_base64(uri)))
    rgba = np.asarray(im.convert("RGBA"), dtype=np.float64) / 255.0
    # official code: np.uint8 truncates floats, so only channels equal to 1.0 survive, then sums channels
    return (np.uint8(rgba).sum(axis=-1) != 0).astype(np.uint8)


def decode_mask(uri: str) -> np.ndarray:
    m = _mask_pixels(uri)
    r = np.array(Image.fromarray(m).resize((IMAGE_SIZE, IMAGE_SIZE))) / 255
    return r != 0


def official_decode(uri: str) -> np.ndarray:
    """Literal transcription of LocalRIVAL10.save_uri_as_img (for the equivalence test)."""
    import matplotlib.image as mpimg

    img = mpimg.imread(io.BytesIO(a2b_base64(uri)), format="png")
    img = np.array(Image.fromarray(np.uint8(img)).resize((224, 224))) / 255
    img = np.sum(img, axis=-1)
    return img != 0
