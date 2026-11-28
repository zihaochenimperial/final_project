"""Load the frozen evaluation protocol (conf/eval/protocol_v1.yaml)."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / "conf" / "eval" / "protocol_v1.yaml"


def load_protocol(path: str | Path = DEFAULT) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)
