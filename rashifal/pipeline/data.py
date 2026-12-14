"""
rashifal/pipeline/data.py

Loads the static list of 12 rashis from data/rashis.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from rashifal.pipeline.models import Rashi

_DATA_PATH = Path("rashifal") / "data" / "rashis.json"


def load_rashis() -> list[Rashi]:
    if not _DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {_DATA_PATH}")
    raw = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
    return [Rashi(**item) for item in raw]


def rashi_by_name(name_hindi: str) -> Rashi:
    name_hindi = name_hindi.strip()
    for r in load_rashis():
        if r.name_hindi == name_hindi:
            return r
    raise ValueError(f"Unknown rashi name: {name_hindi!r}")
