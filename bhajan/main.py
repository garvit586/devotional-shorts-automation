"""
bhajan/main.py — Bhajan Video Generation Pipeline

Workflow for one bhajan:
  llm       → Gemini generates image prompts, video title/desc, 3 Short hooks
  images    → Azure OpenAI generates 10 landscape scene images
  video     → FFmpeg composes full landscape video from images + audio
  detect    → librosa finds best 3 clip timestamps (intro / chorus / outro)
  shorts    → FFmpeg cuts 3 portrait Shorts from the bhajan audio
  upload-video  → YouTube: upload full video, get URL
  upload-shorts → YouTube: upload 3 Shorts with link to main video in description

Usage:
  # Single bhajan — all steps
  python bhajan/main.py --bhajan hanuman_chalisa

  # Specific steps only
  python bhajan/main.py --bhajan hanuman_chalisa --steps llm images video

  # After uploading main video, create & upload Shorts
  python bhajan/main.py --bhajan hanuman_chalisa --steps detect shorts upload-shorts

  # Force regenerate (ignore all cached assets)
  python bhajan/main.py --bhajan hanuman_chalisa --force

  # Watch mode — auto-process any new folder dropped into bhajan/input/
  python bhajan/main.py --watch

Folder layout (run from project root):
  bhajan/input/{name}/audio.mp3      ← download from Suno manually
  bhajan/input/{name}/meta.yaml      ← optional metadata
  bhajan/generated/{name}/           ← all generated assets
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path when run as a script (python bhajan/main.py)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from config.loader import get, load_settings
from bhajan.pipeline.models import (
    BhajanGeneratedContent,
    BhajanMeta,
    BhajanPaths,
    BhajanSpec,
    ClipSpec,
    PipelineStatus,
)
from bhajan.pipeline.llm       import generate_bhajan_content
from bhajan.pipeline.image     import generate_images
from bhajan.pipeline.stock     import fetch_stock_scenes
from bhajan.pipeline.thumbnail import generate_thumbnail
from bhajan.pipeline.detector  import detect_clips
from bhajan.pipeline.video     import compose_video
from bhajan.pipeline.shorts    import compose_shorts
from bhajan.pipeline.upload    import upload_video, upload_shorts

# ── Logging ───────────────────────────────────────────────────────────────────

def _setup_logging() -> None:
    # Console may be cp1252 when output is redirected — don't crash on → ✓ 🙏
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    level = getattr(logging, get("logging.level", "INFO"))
    fmt   = get("logging.format", "%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    log_file = get("logging.log_file", "pipeline.log")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=level, format=fmt, handlers=handlers)

log = logging.getLogger("bhajan.main")

ALL_STEPS = ["llm", "images", "thumbnail", "video", "detect", "shorts", "upload-video", "upload-shorts"]


# ── meta.yaml loader ──────────────────────────────────────────────────────────

def _load_meta(name: str) -> BhajanMeta:
    paths = BhajanPaths(name=name)
    meta  = BhajanMeta(name=name)

    if paths.meta_yaml.exists():
        import yaml
        raw = yaml.safe_load(paths.meta_yaml.read_text(encoding="utf-8")) or {}
        meta = BhajanMeta(
            name=name,
            title=raw.get("title", name.replace("_", " ").title()),
            deity=raw.get("deity", ""),
            mood=raw.get("mood", "devotional"),
            language=raw.get("language", "Hindi"),
            lyrics=raw.get("lyrics", ""),
            gen_lyrics=raw.get("gen_lyrics", ""),
        )
        log.info("Loaded meta.yaml for %s: title=%r, deity=%r", name, meta.title, meta.deity)
    else:
        meta.title = name.replace("_", " ").title()
        log.info("No meta.yaml found for %s — using defaults", name)

    return meta


# ── Single bhajan pipeline ────────────────────────────────────────────────────

def run_bhajan(name: str, steps: list[str], force: bool) -> BhajanSpec:
    meta  = _load_meta(name)
    paths = BhajanPaths(name=name)
    paths.ensure()

    spec = BhajanSpec(meta=meta, paths=paths)

    _banner(f"Bhajan: {meta.title or name}  ({name})")

    if not paths.audio.exists():
        log.error(
            "Audio file not found: %s\n"
            "  → Download the bhajan MP3 from Suno and place it at:\n"
            "      bhajan/input/%s/audio.mp3",
            paths.audio, name,
        )
        spec.status = PipelineStatus.failed
        spec.error  = f"Missing audio: {paths.audio}"
        return spec

    try:
        # ── Step 1: LLM ──────────────────────────────────────────────────────
        if "llm" in steps:
            _step("LLM", "Gemini → image prompts, video title/desc, 3 Short hooks")
            spec.content = generate_bhajan_content(meta, paths, force=force)
            spec.status  = PipelineStatus.llm_done
            _ok(f"LLM done — {len(spec.content.scene_prompts)} scene prompts generated")
        else:
            spec.content = _load_content_cache(paths)

        if spec.content is None:
            log.warning("No LLM content — downstream steps that need it may fail")

        # ── Step 2: Images (AI-generated scenes + Pexels stock ambience) ─────
        if "images" in steps:
            _step("Images", "OpenAI scene images + Pexels stock B-roll")
            saved = generate_images(meta, spec.content, paths, force=force)
            stock = fetch_stock_scenes(meta, spec.content, paths, force=force)
            spec.status = PipelineStatus.images_done
            _ok(f"Images done ({len(saved)} generated, {len(stock)} stock)")

        # ── Step 3: Thumbnail ────────────────────────────────────────────────
        if "thumbnail" in steps:
            _step("Thumbnail", "scene_01.png + gold text overlay → thumbnail.jpg")
            thumb = generate_thumbnail(meta, spec.content, paths, force=force)
            if thumb:
                _ok(f"Thumbnail ready: {thumb.name}")
            else:
                log.warning("Thumbnail skipped — run 'images' step first")

        # ── Step 4: Full video ───────────────────────────────────────────────
        if "video" in steps:
            _step("Video", "FFmpeg → landscape 1920×1080 full bhajan video")
            out = compose_video(meta, spec.content, paths, force=force)
            spec.status = PipelineStatus.video_done
            _ok(f"Full video ready: {out.name}")

        # ── Step 4: Upload main video ────────────────────────────────────────
        if "upload-video" in steps:
            _step("Upload-Video", f"YouTube → {get('youtube.privacy', 'private')}")
            spec.video_url = upload_video(meta, spec.content, paths, force=force)
            spec.status    = PipelineStatus.video_uploaded
            _ok(f"Main video: {spec.video_url}")
        else:
            # Load video URL from upload log if already uploaded
            spec.video_url = _read_video_url(paths)

        # ── Step 5: Detect clips ─────────────────────────────────────────────
        if "detect" in steps:
            _step("Detect", "Whisper verse alignment → complete-verse clip (energy fallback)")
            spec.clips  = detect_clips(paths, meta=meta, force=force)
            spec.status = PipelineStatus.clips_detected
            for c in spec.clips:
                _ok(f"  clip {c.index} ({c.label}): {c.start_seconds:.1f}s for {c.duration_seconds:.1f}s")
        else:
            spec.clips = _load_clips_cache(paths)

        # Inject LLM hook texts into clips if not already set
        if spec.content and spec.clips:
            for clip in spec.clips:
                if not clip.hook_text and clip.index <= len(spec.content.short_hooks):
                    clip.hook_text = spec.content.short_hooks[clip.index - 1]

        # ── Step 6: Compose Shorts ───────────────────────────────────────────
        if "shorts" in steps:
            if not spec.clips:
                log.warning("No clips detected — run 'detect' step first")
            else:
                _step("Shorts", "FFmpeg → 1 portrait Short (1080×1920) with main video link")
                outs = compose_shorts(
                    meta, spec.content, spec.clips, paths,
                    video_url=spec.video_url, force=force,
                )
                spec.status = PipelineStatus.shorts_done
                for p in outs:
                    _ok(f"  {p.name}")

        # ── Step 7: Upload Shorts ────────────────────────────────────────────
        if "upload-shorts" in steps:
            if not spec.clips:
                log.error("No clips — run 'detect' step before 'upload-shorts'")
            else:
                _step("Upload-Shorts", "YouTube → 1 Short linking to main video")
                urls = upload_shorts(
                    meta, spec.content, spec.clips, paths,
                    video_url=spec.video_url, force=force,
                )
                spec.status = PipelineStatus.shorts_uploaded
                for i, url in enumerate(urls, 1):
                    _ok(f"  Short {i}: {url}")

    except Exception as exc:
        spec.status = PipelineStatus.failed
        spec.error  = str(exc)
        log.error("Pipeline failed for %s: %s", name, exc, exc_info=True)

    return spec


# ── Watch mode ────────────────────────────────────────────────────────────────

def run_watch(steps: list[str], force: bool, poll_interval: int = 30) -> None:
    input_root = Path("bhajan") / "input"
    input_root.mkdir(parents=True, exist_ok=True)
    log.info("Watch mode — scanning %s every %ds for new bhajans…", input_root, poll_interval)

    processed: set[str] = set()

    while True:
        candidates = [
            d.name
            for d in sorted(input_root.iterdir())
            if d.is_dir() and (d / "audio.mp3").exists()
        ]

        for name in candidates:
            paths = BhajanPaths(name=name)
            # Skip if fully uploaded (unless force)
            if not force and paths.upload_log.exists():
                log_data = json.loads(paths.upload_log.read_text(encoding="utf-8"))
                if log_data.get("video_url") and name not in processed:
                    log.info("Skipping %s — already uploaded (use --force to reprocess)", name)
                    processed.add(name)
                    continue

            if name not in processed or force:
                log.info("New bhajan detected: %s", name)
                spec = run_bhajan(name, steps, force)
                _print_summary([spec])
                if spec.status != PipelineStatus.failed:
                    processed.add(name)

        time.sleep(poll_interval)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_content_cache(paths: BhajanPaths) -> BhajanGeneratedContent | None:
    if paths.metadata_json.exists():
        data = json.loads(paths.metadata_json.read_text(encoding="utf-8"))
        return BhajanGeneratedContent(**data)
    return None


def _load_clips_cache(paths: BhajanPaths) -> list[ClipSpec]:
    if paths.clips_json.exists():
        raw = json.loads(paths.clips_json.read_text(encoding="utf-8"))
        return [ClipSpec(**c) for c in raw]
    return []


def _read_video_url(paths: BhajanPaths) -> str:
    if paths.upload_log.exists():
        data = json.loads(paths.upload_log.read_text(encoding="utf-8"))
        return data.get("video_url", "")
    return ""


def _banner(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def _step(name: str, desc: str) -> None:
    print(f"\n  [{name}] {desc}")


def _ok(msg: str) -> None:
    print(f"  ✓ {msg}")


def _print_summary(specs: list[BhajanSpec]) -> None:
    print(f"\n{'='*60}  SUMMARY  {'='*60}")
    for spec in specs:
        icon = "✓" if spec.status != PipelineStatus.failed else "✗"
        err  = f"  → {spec.error[:80]}" if spec.error else ""
        print(f"  {icon}  {spec.meta.name}  [{spec.status.value}]{err}")
        if spec.video_url:
            print(f"     Main video : {spec.video_url}")
        log_data = _read_log_safe(spec.paths)
        for i in range(1, 4):
            url = log_data.get(f"short_{i:02d}_url")
            if url:
                print(f"     Short {i}     : {url}")
    print("="*130 + "\n")


def _read_log_safe(paths: BhajanPaths) -> dict:
    try:
        if paths.upload_log.exists():
            return json.loads(paths.upload_log.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    _setup_logging()
    load_settings()

    parser = argparse.ArgumentParser(
        description="Bhajan Video Generation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--bhajan", metavar="NAME",
        help="Bhajan folder name (e.g. hanuman_chalisa)",
    )
    group.add_argument(
        "--watch", action="store_true",
        help="Watch bhajan/input/ for new folders and process automatically",
    )
    parser.add_argument(
        "--steps", nargs="+", choices=ALL_STEPS, default=ALL_STEPS,
        metavar="STEP",
        help=f"Steps to run (default: all). Choices: {', '.join(ALL_STEPS)}",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Regenerate all assets even if cached",
    )
    parser.add_argument(
        "--poll", type=int, default=30, metavar="SECONDS",
        help="Watch mode: poll interval in seconds (default: 30)",
    )
    args = parser.parse_args()

    if args.watch:
        run_watch(args.steps, args.force, poll_interval=args.poll)
    else:
        spec = run_bhajan(args.bhajan, args.steps, args.force)
        _print_summary([spec])
        sys.exit(0 if spec.status != PipelineStatus.failed else 1)


if __name__ == "__main__":
    main()
