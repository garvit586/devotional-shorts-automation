"""
meditation/generate.py — Fetch visual + process audio for review.

Usage:
  python -m meditation.generate <name>
  python -m meditation.generate <name> --force

Place your audio at meditation/input/<name>/audio.mp3
and a meta.yaml alongside it before running.

After this runs, check:
  meditation/generated/<name>/visual.mp4  (or visual.jpg)
  meditation/generated/<name>/loop_audio.mp3

Then approve with:
  python -m meditation.approve <name>
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import logging

import yaml

from config.loader import get, load_settings
from meditation.pipeline.models import MeditationMeta, MeditationPaths
from meditation.pipeline.stock import fetch_visual
from meditation.pipeline.audio import process_audio

log = logging.getLogger("meditation.generate")


def _setup_logging() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def _load_meta(name: str) -> MeditationMeta:
    paths = MeditationPaths(name=name)
    meta = MeditationMeta(name=name)
    if paths.meta_yaml.exists():
        raw = yaml.safe_load(paths.meta_yaml.read_text(encoding="utf-8")) or {}
        meta = MeditationMeta(
            name=name,
            title=raw.get("title", ""),
            mood=raw.get("mood", "calming"),
            style=raw.get("style", "ambient"),
            type=raw.get("type", "ambient"),
            target_hz=raw.get("target_hz"),
            nature_sound=raw.get("nature_sound", "none"),
            duration_hours=raw.get("duration_hours", 1.5),
            search_query=raw.get("search_query", ""),
            tags=raw.get("tags", []),
        )
    return meta


def main() -> None:
    _setup_logging()
    load_settings()

    parser = argparse.ArgumentParser(description="Meditation pipeline — fetch visual + process audio")
    parser.add_argument("name", help="Folder name under meditation/input/")
    parser.add_argument("--force", action="store_true", help="Regenerate even if cached")
    args = parser.parse_args()

    meta = _load_meta(args.name)
    paths = MeditationPaths(name=args.name)
    paths.ensure()

    if not paths.audio.exists():
        print(f"\nAudio not found: {paths.audio}")
        print(f"Place your MP3 at meditation/input/{args.name}/audio.mp3 and try again.")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Meditation: {meta.title or args.name}")
    print(f"  Style : {meta.style}  |  Mood: {meta.mood}")
    hz_str = f"{int(meta.target_hz)}Hz" if meta.target_hz else "no shift"
    print(f"  Freq  : {hz_str}  |  Duration: {meta.duration_hours}h  |  Nature: {meta.nature_sound}")
    print(f"{'='*60}\n")

    # Step 1: fetch visual
    print("  [Visual] Searching Pexels / Pixabay → AI illustration fallback…")
    result = fetch_visual(meta, paths, force=args.force)
    if result == "video":
        print(f"  ✓ Video visual ready → {paths.visual_video.name}")
    elif result == "photo":
        src = "AI-generated" if (paths.generated_dir / "_thumbnail_raw.jpg").exists() else "stock"
        print(f"  ✓ Photo visual ready ({src}) → {paths.visual_photo.name}")
    else:
        print("  ✗ No visual — check errors above. Options:")
        print("      • Set OPENAI_API_KEY in .env  (AI Indian spiritual art)")
        print("      • Set PEXELS_API_KEY in .env  (stock nature footage)")
        print(f"      • Place visual.mp4 / visual.jpg in meditation/input/{args.name}/")

    # Step 2: process audio
    print(f"  [Audio] Pitch shift + nature mix + loop to {meta.duration_hours}h…")
    loop = process_audio(meta, paths, force=args.force)
    size_mb = loop.stat().st_size / 1e6
    print(f"  ✓ Loop audio ready → {loop}  ({size_mb:.0f} MB)")

    print(f"\n{'='*60}  REVIEW  {'='*60}")
    print(f"  Listen : {paths.loop_audio}")
    visual = paths.visual()
    if visual:
        print(f"  Visual : {visual}")
    else:
        print("  Visual : (none — place visual.mp4 or visual.jpg manually before approving)")
    print()
    print("  When happy, run:")
    print(f"    python -m meditation.approve {args.name}")
    print("="*122)


if __name__ == "__main__":
    main()
