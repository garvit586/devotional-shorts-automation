"""
bhajan/generate.py — Step 1 of the review-queue workflow.

Generates ACE-Step audio takes for a bhajan from the library so you can pick
the best one by ear before anything is published.

  bhajan/library/{name}/meta.yaml   ← lyrics + style config (content backlog)
  bhajan/review/{name}/take*.mp3    ← generated takes land here for listening

Usage (from project root):
  python -m bhajan.generate hanuman-chalisa
  python -m bhajan.generate hanuman-chalisa --duration 120   # force short version

Then listen to bhajan/review/{name}/ and approve the winner:
  python -m bhajan.approve hanuman-chalisa 3

meta.yaml fields used here (all others pass through to the main pipeline):
  lyrics:      plain lyrics — used by the LLM step for descriptions
  gen_lyrics:  optional, lyrics with [verse] section tags — used for singing;
               falls back to `lyrics` if absent
  styles:      optional {key: prompt} mapping — overrides bhajan.music.styles
  duration:    optional seconds — normally omit so the song ends with the lyrics
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import logging
import shutil

import yaml

from config.loader import get, load_settings
from bhajan.pipeline.music import ensure_server, generate_takes

log = logging.getLogger("bhajan.generate")

LIBRARY_ROOT = Path("bhajan") / "library"
REVIEW_ROOT = Path("bhajan") / "review"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    load_settings()

    parser = argparse.ArgumentParser(description="Generate bhajan audio takes for review")
    parser.add_argument("name", help="Library folder name (e.g. hanuman-chalisa)")
    parser.add_argument(
        "--duration", type=float, default=None, metavar="SECONDS",
        help="Force a target duration (default: let the model end with the lyrics)",
    )
    args = parser.parse_args()

    lib_dir = LIBRARY_ROOT / args.name
    meta_path = lib_dir / "meta.yaml"
    if not meta_path.exists():
        candidates = sorted(d.name for d in LIBRARY_ROOT.iterdir() if d.is_dir()) \
            if LIBRARY_ROOT.exists() else []
        raise SystemExit(
            f"No meta.yaml at {meta_path}\n"
            f"Available in library: {', '.join(candidates) or '(empty)'}"
        )

    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
    lyrics = (meta.get("gen_lyrics") or meta.get("lyrics") or "").strip()
    if not lyrics:
        raise SystemExit(f"meta.yaml has no lyrics/gen_lyrics — nothing to sing: {meta_path}")

    styles = meta.get("styles") or get("bhajan.music.styles", {})
    if not styles:
        raise SystemExit("No styles configured (bhajan.music.styles or meta.yaml styles)")
    duration = args.duration or meta.get("duration")

    review_dir = REVIEW_ROOT / args.name
    review_dir.mkdir(parents=True, exist_ok=True)
    # meta.yaml travels with the takes so approve can hand it to the pipeline
    shutil.copy2(meta_path, review_dir / "meta.yaml")

    print(f"\nGenerating {len(styles)} styles x "
          f"{get('bhajan.music.takes_per_style', 2)} takes for: {args.name}")
    ensure_server()
    manifest = generate_takes(lyrics, dict(styles), review_dir, duration_seconds=duration)

    print(f"\n{'='*60}")
    print(f"  {len(manifest)} takes ready in {review_dir}")
    for m in manifest:
        print(f"    take {m['take']}: {m['file']}  [{m['style']}]")
    print(f"\n  Listen, then approve the best one:")
    print(f"    python -m bhajan.approve {args.name} <take-number>")
    print("="*60)


if __name__ == "__main__":
    main()
