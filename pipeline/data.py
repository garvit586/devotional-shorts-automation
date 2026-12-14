"""
pipeline/data.py

Loads verse data from data/chapterN.json and resolves VersePaths.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from config.loader import get
from pipeline.models import Verse, VersePaths


def _data_path(chapter: int) -> Path:
    return Path(get("paths.data_dir", "data")) / f"chapter{chapter}.json"


def _generated_base(chapter: int, verse: int) -> Path:
    return (
        Path(get("paths.generated_dir", "generated"))
        / f"ch{chapter:02d}"
        / f"v{verse:02d}"
    )


def load_verses(chapter: int) -> list[Verse]:
    path = _data_path(chapter)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    verses = []
    for item in raw:
        if "error" in item:
            continue
        verses.append(
            Verse(
                chapter=item["chapter"],
                verse=item["verse"],
                sanskrit=_clean(item.get("sanskrit", "")),
                transliteration=_clean(item.get("transliteration", "")),
                hindi=item.get("hindi", ""),
                english=item.get("english", ""),
            )
        )
    return verses


def load_verse(chapter: int, verse: int) -> Verse:
    verses = load_verses(chapter)
    for v in verses:
        if v.verse == verse:
            return v
    raise ValueError(f"Verse {verse} not found in chapter {chapter}")


def get_verse_paths(verse: Verse) -> VersePaths:
    return VersePaths(
        verse_id=verse.id,
        base_dir=_generated_base(verse.chapter, verse.verse),
    )


def _clean(text: str) -> str:
    return re.sub(r"\|\|\d+-\d+\|\|", "", text).strip()
