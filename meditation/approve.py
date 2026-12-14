"""
meditation/approve.py — Compose full video + upload to YouTube.

Usage:
  python -m meditation.approve <name>
  python -m meditation.approve <name> --no-upload   # compose only
  python -m meditation.approve <name> --force        # recompose even if cached

Run after reviewing the output of:
  python -m meditation.generate <name>
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import logging

import yaml

from config.loader import get, load_settings
from meditation.pipeline.models import MeditationMeta, MeditationPaths, PipelineStatus, MeditationSpec
from meditation.pipeline.llm import generate_metadata
from meditation.pipeline.thumbnail import generate_thumbnail
from meditation.pipeline.video import compose_video
from meditation.pipeline.upload import upload_video

log = logging.getLogger("meditation.approve")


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

    parser = argparse.ArgumentParser(description="Meditation pipeline — compose + upload")
    parser.add_argument("name", help="Folder name under meditation/input/")
    parser.add_argument("--no-upload", action="store_true", help="Compose video but skip upload")
    parser.add_argument("--force", action="store_true", help="Recompose even if cached")
    args = parser.parse_args()

    meta = _load_meta(args.name)
    paths = MeditationPaths(name=args.name)
    spec = MeditationSpec(meta=meta, paths=paths)

    print(f"\n{'='*60}")
    print(f"  Approve: {meta.title or args.name}")
    print(f"{'='*60}\n")

    try:
        # Step 1: LLM metadata
        print("  [LLM] Generating title, description, tags…")
        metadata = generate_metadata(meta, paths, force=args.force)
        spec.status = PipelineStatus.llm_done
        print(f"  ✓ Title: {metadata.get('title', '')[:80]}")

        # Step 2: Generate thumbnail (AI illustration + text overlay)
        print("  [Thumb] Generating thumbnail with Indian spiritual art…")
        try:
            thumb = generate_thumbnail(meta, paths, metadata, force=args.force)
            if thumb:
                print(f"  ✓ Thumbnail: {thumb.name}")
            else:
                print("  ~ Thumbnail skipped (set OPENAI_API_KEY for AI art, or add visual.jpg)")
        except Exception as exc:
            log.warning("Thumbnail generation failed (non-fatal): %s", exc)
            print(f"  ~ Thumbnail failed: {exc}")

        # Step 3: Compose video
        size_hint = f"~{int(meta.duration_hours * 4)}-{int(meta.duration_hours * 8)} GB"
        print(f"  [Video] Composing {meta.duration_hours}h video ({size_hint}, this takes a while)…")
        out = compose_video(meta, paths, force=args.force)
        spec.status = PipelineStatus.video_done
        size_gb = out.stat().st_size / 1e9
        print(f"  ✓ Video ready: {out.name}  ({size_gb:.2f} GB)")

        # Step 4: Upload
        if not args.no_upload:
            privacy = get("meditation.youtube.privacy", "unlisted")
            print(f"  [Upload] YouTube → {privacy}…")
            url = upload_video(meta, paths, metadata, force=args.force)
            spec.status = PipelineStatus.uploaded
            spec.video_url = url
            print(f"  ✓ Uploaded: {url}")
        else:
            print("  [Upload] Skipped (--no-upload)")

    except Exception as exc:
        spec.status = PipelineStatus.failed
        spec.error = str(exc)
        log.error("Pipeline failed: %s", exc, exc_info=True)

    print(f"\n{'='*60}  SUMMARY  {'='*60}")
    icon = "✓" if spec.status != PipelineStatus.failed else "✗"
    print(f"  {icon}  {args.name}  [{spec.status.value}]")
    if spec.video_url:
        print(f"     Video: {spec.video_url}")
    if spec.error:
        print(f"     Error: {spec.error[:100]}")
    if spec.status == PipelineStatus.uploaded:
        print("\n  Review the unlisted video on YouTube, then make it public in YouTube Studio.")
    print("="*122)

    sys.exit(0 if spec.status != PipelineStatus.failed else 1)


if __name__ == "__main__":
    main()
