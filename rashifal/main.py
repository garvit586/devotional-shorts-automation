"""
rashifal/main.py — Daily Rashifal (Horoscope) Shorts Pipeline

Workflow for one day:
  script     → Gemini generates the video script (hook + 12 rashi lines + cta)
  rich       → Gemini generates rich per-rashi content (career/money/love/health/
               lucky color+number/advice) used only for the YouTube description
  narration  → edge-tts narration for hook / each rashi line / cta (14 files)
  compose    → FFmpeg composes the combined 1080x1920 Short (14 segments concatenated)
  metadata   → Gemini generates YouTube title/description/tags/pinned_comment
  upload     → YouTube upload

Usage:
  # One-off: build the 60-image zodiac art pool (5 images x 12 rashis)
  python rashifal/main.py --build-assets

  # Full daily run for today
  python rashifal/main.py

  # Specific date
  python rashifal/main.py --date 2026-08-10

  # Specific steps only
  python rashifal/main.py --steps script rich narration compose metadata

  # Force regenerate (ignore all cached assets)
  python rashifal/main.py --force
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

# Ensure project root is on sys.path when run as a script (python rashifal/main.py)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Windows console defaults to cp1252, which can't print Devanagari or Unicode
# symbols (✓ ✗ …) — this pipeline's output is almost entirely Hindi text.
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import argparse
import datetime
import json
import logging

from config.loader import get, load_settings
from pipeline.models import VideoMetadata
from rashifal.pipeline.models import (
    PipelineStatus,
    RashifalPaths,
    RashifalRichContent,
    RashifalScript,
    RashifalSpec,
)
from rashifal.pipeline.llm import generate_script, generate_rich_content
from rashifal.pipeline.assets import build_rashi_assets
from rashifal.pipeline.narration import generate_all_narration
from rashifal.pipeline.composer import compose_short
from rashifal.pipeline.metadata import generate_metadata
from rashifal.pipeline.upload import upload_short

# ── Logging ───────────────────────────────────────────────────────────────────

def _setup_logging() -> None:
    level = getattr(logging, get("logging.level", "INFO"))
    fmt = get("logging.format", "%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    log_file = get("logging.log_file", "pipeline.log")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=level, format=fmt, handlers=handlers)

log = logging.getLogger("rashifal.main")

ALL_STEPS = ["script", "rich", "narration", "compose", "metadata", "upload"]


# ── Single day pipeline ────────────────────────────────────────────────────────

def run_day(date: str, steps: list[str], force: bool) -> RashifalSpec:
    paths = RashifalPaths(date=date)
    paths.ensure()

    spec = RashifalSpec(date=date, paths=paths)

    _banner(f"Rashifal — {date}")

    try:
        # ── Step 1: video script ─────────────────────────────────────────────
        if "script" in steps:
            _step("Script", "Gemini → hook + 12 rashi lines + cta")
            spec.script = generate_script(date, paths, force=force)
            spec.status = PipelineStatus.script_done
            _ok(f"Script done ({len(spec.script.rashis)} rashis)")
        elif paths.script_json.exists():
            spec.script = RashifalScript(**json.loads(paths.script_json.read_text(encoding="utf-8")))

        # ── Step 2: rich content (description material) ──────────────────────
        if "rich" in steps:
            _step("Rich", "Gemini → career/money/love/health/lucky color+number/advice per rashi")
            spec.rich = generate_rich_content(date, paths, force=force)
            spec.status = PipelineStatus.rich_done
            _ok("Rich content done")
        elif paths.rich_content_json.exists():
            spec.rich = RashifalRichContent(**json.loads(paths.rich_content_json.read_text(encoding="utf-8")))

        # ── Step 3: narration ─────────────────────────────────────────────────
        if "narration" in steps:
            if spec.script is None:
                raise RuntimeError("No script available — run 'script' step first")
            _step("Narration", "edge-tts → hook / 12 rashi lines / cta (14 files)")
            generate_all_narration(spec.script, paths, force=force)
            spec.status = PipelineStatus.narration_done
            _ok("Narration done")

        # ── Step 4: compose ──────────────────────────────────────────────────
        if "compose" in steps:
            if spec.script is None:
                raise RuntimeError("No script available — run 'script' step first")
            _step("Compose", "FFmpeg → 14-segment Ken Burns + text + audio → short.mp4")
            out = compose_short(spec.script, paths, force=force)
            spec.status = PipelineStatus.video_done
            _ok(f"Short ready: {out.name}")

        # ── Step 5: metadata ──────────────────────────────────────────────────
        if "metadata" in steps:
            if spec.rich is None:
                raise RuntimeError("No rich content available — run 'rich' step first")
            _step("Metadata", "Gemini → YouTube title, description & tags")
            spec.status = PipelineStatus.metadata_done
            metadata = generate_metadata(date, spec.rich, paths, force=force)
            _ok(f"Title: {metadata.title[:60]}")
        else:
            metadata = None
            if paths.metadata_json.exists():
                metadata = VideoMetadata(**json.loads(paths.metadata_json.read_text(encoding="utf-8")))

        # ── Step 6: upload ────────────────────────────────────────────────────
        if "upload" in steps:
            if metadata is None:
                raise RuntimeError("No metadata available — run 'metadata' step first")
            _step("Upload", f"YouTube → {get('rashifal.youtube.privacy', get('youtube.privacy', 'private'))}")
            spec.video_url = upload_short(date, metadata, paths, force=force)
            spec.status = PipelineStatus.uploaded
            _ok(f"Uploaded: {spec.video_url}")

    except Exception as exc:
        spec.status = PipelineStatus.failed
        spec.error = str(exc)
        log.error("Pipeline failed for %s: %s", date, exc, exc_info=True)

    return spec


# ── Summary ───────────────────────────────────────────────────────────────────

def _print_summary(spec: RashifalSpec) -> None:
    print(f"\n{'='*60}")
    print(f"  RASHIFAL SUMMARY — {spec.date}")
    print(f"{'='*60}")
    icon = "✓" if spec.status != PipelineStatus.failed else "✗"
    err = f"  → {spec.error[:80]}" if spec.error else ""
    print(f"  {icon} [{spec.status.value}]{err}")
    if spec.video_url:
        print(f"  URL: {spec.video_url}")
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
    load_settings()

    parser = argparse.ArgumentParser(
        description="Daily Rashifal (Horoscope) Shorts Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--date", default=None, help="Date YYYY-MM-DD (default: today)")
    parser.add_argument(
        "--steps", nargs="+", choices=ALL_STEPS, default=ALL_STEPS,
        metavar="STEP",
        help=f"Steps to run (default: all). Choices: {', '.join(ALL_STEPS)}",
    )
    parser.add_argument("--force", action="store_true", help="Regenerate even if cached")
    parser.add_argument(
        "--build-assets", action="store_true",
        help="One-off: generate the 60-image zodiac art pool (5 per rashi), then exit",
    )
    args = parser.parse_args()

    if args.build_assets:
        _banner("Building rashi asset pool (5 images x 12 rashis)")
        saved = build_rashi_assets(force=args.force)
        total = sum(len(v) for v in saved.values())
        _ok(f"Assets ready: {total} images across {len(saved)} rashis")
        return

    date = args.date
    if date is None:
        date = datetime.date.today().isoformat()

    spec = run_day(date, args.steps, args.force)
    _print_summary(spec)
    sys.exit(0 if spec.status != PipelineStatus.failed else 1)


if __name__ == "__main__":
    main()
