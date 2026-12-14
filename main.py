"""
main.py — Bhagavad Gita Video Generation Pipeline

Usage:
  # Single verse
  python main.py --chapter 1 --verse 3

  # All verses in a chapter
  python main.py --chapter 1

  # Skip steps already completed (default — uses cached assets)
  python main.py --chapter 1 --verse 3

  # Force regenerate everything even if cached
  python main.py --chapter 1 --verse 3 --force

  # Run only specific steps
  python main.py --chapter 1 --verse 3 --steps llm chant images
  python main.py --chapter 1 --verse 3 --steps compose

Available steps: llm  chant  narration  images  compose
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time
from pathlib import Path

# Windows console defaults to cp1252 which can't print Unicode symbols (✓ ✗ …)
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from config.loader import get, load_settings
from pipeline.chant.sanskrit_model import generate_chant
from pipeline.composer.ffmpeg import compose_short
from pipeline.data import get_verse_paths, load_verse, load_verses
from pipeline.image.generator import generate_images
from pipeline.llm.gemini import generate_verse_content
from pipeline.llm.metadata import generate_verse_metadata
from pipeline.models import GeneratedContent, PipelineStatus, ShortSpec, Verse, VersePaths, VideoMetadata
from pipeline.narration.cosy import generate_hook_audio, generate_narration
from pipeline.upload.youtube import upload_short

# ── Logging setup ─────────────────────────────────────────────────────────────

def _setup_logging() -> None:
    level = getattr(logging, get("logging.level", "INFO"))
    fmt   = get("logging.format", "%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    log_file = get("logging.log_file", "pipeline.log")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=level, format=fmt, handlers=handlers)

log = logging.getLogger("main")

ALL_STEPS = ["llm", "chant", "narration", "images", "compose", "metadata", "upload"]


# ── Single verse pipeline ─────────────────────────────────────────────────────

def run_verse(
    verse: Verse,
    steps: list[str],
    force: bool,
) -> ShortSpec:
    paths = get_verse_paths(verse)
    paths.ensure()

    spec = ShortSpec(
        verse=verse,
        content=GeneratedContent(
            chapter=verse.chapter, verse=verse.verse,
            hindi_meaning="", narration_script="",
            life_lesson="", scene_prompts=[],
        ),
        paths=paths,
        metadata=None,
    )

    _banner(f"Chapter {verse.chapter} · Verse {verse.verse}  ({verse.id})")

    try:
        # ── Step 1: LLM content generation ───────────────────────────────────
        if "llm" in steps:
            _step("LLM", "Gemini 2.5 Flash → Hindi meaning, narration, lesson, 5 scene prompts")
            spec.content = generate_verse_content(verse, paths, force=force)
            spec.status = PipelineStatus.content_done
            _ok("LLM done")
        else:
            # Load from cache if skipping llm step
            if paths.content_json.exists():
                spec.content = GeneratedContent(
                    **json.loads(paths.content_json.read_text(encoding="utf-8"))
                )
            else:
                log.warning("Skipping LLM step but content.json not found — downstream steps may fail")

        # ── Step 2: Sanskrit chant ────────────────────────────────────────────
        if "chant" in steps:
            _step("Chant", "Sanskrit TTS → chant MP3 (with tanpura + reverb)")
            generate_chant(verse, paths, force=force)
            spec.status = PipelineStatus.chant_done
            _ok("Chant done")

        # ── Step 3: Hindi narration + hook audio ─────────────────────────────
        if "narration" in steps:
            _step("Narration", "edge-tts → hook WAV + Hindi narration WAV")
            generate_hook_audio(verse, spec.content, paths, force=force)
            generate_narration(verse, spec.content, paths, force=force)
            spec.status = PipelineStatus.narration_done
            _ok("Narration done")

        # ── Step 4: Scene images ──────────────────────────────────────────────
        if "images" in steps:
            n_img = get("image.images_per_verse", 5)
            _step("Images", f"Azure OpenAI → {n_img} scene image(s) (1080×1920)")
            saved = generate_images(verse, spec.content, paths, force=force)
            spec.status = PipelineStatus.images_done
            _ok(f"Images done ({len(saved)} saved)")

        # ── Step 5: Video composition ─────────────────────────────────────────
        if "compose" in steps:
            _step("Compose", "FFmpeg → Ken Burns + audio mix + text overlays → MP4")
            out = compose_short(verse, spec.content, paths, force=force)
            spec.status = PipelineStatus.short_done
            _ok(f"Short ready: {out.name}")

        # ── Step 6: Metadata generation ───────────────────────────────────────
        if "metadata" in steps:
            _step("Metadata", "Gemini → YouTube title, description & tags")
            spec.metadata = generate_verse_metadata(verse, spec.content, paths, force=force)
            _ok(f"Title: {spec.metadata.title[:60]}")

        # ── Step 7: YouTube upload ────────────────────────────────────────────
        if "upload" in steps:
            if spec.metadata is None:
                spec.metadata = generate_verse_metadata(verse, spec.content, paths, force=False)
            _step("Upload", f"YouTube → {get('youtube.privacy', 'private')}")
            url = upload_short(verse, spec.metadata, paths, force=force)
            spec.status = PipelineStatus.short_done
            _ok(f"Uploaded: {url}")

    except Exception as exc:
        spec.status = PipelineStatus.failed
        spec.error = str(exc)
        log.error("Pipeline failed for %s: %s", verse.id, exc)

    return spec


# ── Chapter batch runner ──────────────────────────────────────────────────────

def run_chapter(chapter: int, steps: list[str], force: bool) -> list[ShortSpec]:
    verses = load_verses(chapter)
    _banner(f"Chapter {chapter} — {len(verses)} verses")

    results: list[ShortSpec] = []
    for i, verse in enumerate(verses, 1):
        log.info("[%d/%d] %s", i, len(verses), verse.id)
        spec = run_verse(verse, steps, force)
        results.append(spec)

        # Progress summary after each verse
        done  = sum(1 for s in results if s.status == PipelineStatus.short_done)
        failed = sum(1 for s in results if s.status == PipelineStatus.failed)
        log.info("Progress: %d done, %d failed of %d total", done, failed, len(results))

    _print_summary(results)
    return results


# ── Summary ───────────────────────────────────────────────────────────────────

def _print_summary(results: list[ShortSpec]) -> None:
    print(f"\n{'='*60}")
    print(f"  PIPELINE SUMMARY")
    print(f"{'='*60}")
    for spec in results:
        icon = "✓" if spec.status == PipelineStatus.short_done else "✗"
        err  = f"  → {spec.error[:60]}" if spec.error else ""
        print(f"  {icon} {spec.verse.id}  [{spec.status.value}]{err}")
    done   = sum(1 for s in results if s.status == PipelineStatus.short_done)
    failed = sum(1 for s in results if s.status == PipelineStatus.failed)
    print(f"\n  Done: {done}  Failed: {failed}  Total: {len(results)}")
    print(f"{'='*60}\n")


# ── Console helpers ───────────────────────────────────────────────────────────

def _banner(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def _step(name: str, desc: str) -> None:
    print(f"\n  [{name}] {desc}")


def _ok(msg: str) -> None:
    print(f"  ✓ {msg}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    _setup_logging()

    parser = argparse.ArgumentParser(
        description="Bhagavad Gita YouTube Shorts Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--chapter", type=int, required=True, help="Chapter number")
    parser.add_argument("--verse",   type=int, default=None,  help="Verse number (omit for all)")
    parser.add_argument(
        "--steps", nargs="+", choices=ALL_STEPS, default=ALL_STEPS,
        metavar="STEP",
        help=f"Steps to run (default: all). Choices: {', '.join(ALL_STEPS)}",
    )
    parser.add_argument("--force", action="store_true", help="Regenerate even if cached")
    args = parser.parse_args()

    load_settings()  # validate config loads cleanly at startup

    if args.verse is not None:
        verse = load_verse(args.chapter, args.verse)
        spec  = run_verse(verse, args.steps, args.force)
        _print_summary([spec])
        if spec.status == PipelineStatus.failed:
            sys.exit(1)
    else:
        specs = run_chapter(args.chapter, args.steps, args.force)
        if any(s.status == PipelineStatus.failed for s in specs):
            sys.exit(1)


if __name__ == "__main__":
    main()
