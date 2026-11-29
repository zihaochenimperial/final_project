import base64
import io
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from warden.data.rival10 import ALL_ATTRS, LOCAL_PARTS, WHOLE_OBJECT_ATTRS, Rival10, decode_mask, official_decode

ROOT = Path(os.environ.get("WARDEN_DATA_ROOT", Path(__file__).resolve().parents[1] / "data/raw/rival10"))


def _palette_png(h=479, w=500, seed=0):
    # RIVAL10 masks: 1-bit palette PNG, index 0 transparent black, index 1 opaque green
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:h, :w]
    m = ((yy - rng.integers(100, 380)) ** 2 + (xx - rng.integers(100, 400)) ** 2) < rng.integers(20, 90) ** 2
    im = Image.fromarray(m.astype(np.uint8), mode="P")
    im.putpalette([0, 0, 0, 44, 160, 44] + [0] * 762)
    im.info["transparency"] = bytes([0, 255])
    buf = io.BytesIO(); im.save(buf, format="PNG", transparency=bytes([0, 255]))
    return base64.b64encode(buf.getvalue()).decode()


@pytest.mark.parametrize("seed", range(5))
def test_decode_matches_official(seed):
    uri = _palette_png(seed=seed)
    a, b = decode_mask(uri), official_decode(uri)
    assert a.shape == (224, 224) and a.any()
    assert np.array_equal(a, b)


def test_attr_lists():
    assert len(ALL_ATTRS) == 18 and len(LOCAL_PARTS) == 11 and len(WHOLE_OBJECT_ATTRS) == 7


@pytest.mark.skipif(not (ROOT / "meta").exists(), reason="RIVAL10 not downloaded")
def test_counts_on_real_data():
    ds = Rival10(ROOT)
    assert sum(1 for _ in ds.records("train")) == 21098
    assert sum(1 for _ in ds.records("test")) == 5286
