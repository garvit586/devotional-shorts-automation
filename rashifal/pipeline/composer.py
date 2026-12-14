"""
rashifal/pipeline/composer.py

Builds the combined daily Short: hook segment + 12 rashi segments + cta segment,
each with its own image (Ken Burns), its own drawtext overlay, and its own narration
audio, concatenated into one 1080x1920 MP4.

Reuses the generic Ken Burns / text / ffmpeg-path helpers from
pipeline/composer/ffmpeg.py verbatim — rashifal Shorts are the same portrait
1080x1920 dimensions the root composer already targets, so no local
reimplementation is needed (unlike bhajan/pipeline/video.py, which is landscape).
"""

from __future__ import annotations

import logging
import random
import shutil
from pathlib import Path

from config.loader import get
from pipeline.composer.ffmpeg import (
    _AR,
    _ABITRATE,
    _CRF,
    _FONT_DEV,
    _H,
    _KB_MODES,
    _PRESET,
    _W,
    _esc,
    _ffmpeg,
    _make_kb_clip,
    _probe_duration,
    _run,
    _win,
    _wrap,
)
from rashifal.pipeline.data import load_rashis, rashi_by_name
from rashifal.pipeline.models import RashifalPaths, RashifalScript

log = logging.getLogger(__name__)

_MAX_DURATION = get("rashifal.composer.max_duration", 75)
_FONT_PATH = _FONT_DEV.replace(":", "\\:")


# ── Image selection (seeded — stable per day, varies day to day) ────────────

def _pick_image(paths: RashifalPaths, rashi_key: str, date: str) -> Path:
    images = sorted(paths.rashi_assets(rashi_key))
    if not images:
        raise FileNotFoundError(
            f"No pooled images for rashi '{rashi_key}' — run 'main.py --build-assets' first"
        )
    rng = random.Random(f"{date}:{rashi_key}")
    return rng.choice(images)


def _pick_background(paths: RashifalPaths, date: str, tag: str) -> Path:
    """Hook/cta backgrounds — pick from the full pool across all rashis, seeded by date+tag."""
    all_images: list[Path] = []
    for rashi in load_rashis():
        all_images.extend(sorted(paths.rashi_assets(rashi.key)))
    if not all_images:
        raise FileNotFoundError("No pooled images found — run 'main.py --build-assets' first")
    rng = random.Random(f"{date}:{tag}")
    return rng.choice(all_images)


# ── Text overlay ───────────────────────────────────────────────────────────────

def _segment_overlay(top_label: str | None, body_text: str) -> str:
    filters: list[str] = []

    if top_label:
        # Bigger + upper-middle (~27% down) rather than dead-center — stays clear
        # of the artwork's usual central focal point while still reading as
        # prominent, and doesn't collide with the body text near the bottom.
        filters.append(
            f"drawtext=text='{_esc(top_label)}':fontfile='{_FONT_PATH}':fontsize=76"
            f":fontcolor=gold:x=(w-text_w)/2:y={int(_H * 0.27)}"
            f":shadowcolor=black:shadowx=4:shadowy=4"
            f":box=1:boxcolor=black@0.35:boxborderw=16"
        )

    body_lines = _wrap(body_text, max_chars=28)
    line_spacing = 56
    block_height = len(body_lines) * line_spacing
    start_y = _H - 140 - block_height
    for idx, line in enumerate(body_lines):
        y = start_y + idx * line_spacing
        filters.append(
            f"drawtext=text='{_esc(line)}':fontfile='{_FONT_PATH}':fontsize=40"
            f":fontcolor=white:x=(w-text_w)/2:y={y}"
            f":shadowcolor=black:shadowx=2:shadowy=2"
            f":box=1:boxcolor=black@0.35:boxborderw=10"
        )

    return ",".join(filters)


# ── Thumbnail: static image built from the hook background + hook text ──────
# Deliberately NOT a frame grab from the composed video — the video's drawtext
# is sized for on-screen playback, and mid-zoom Ken Burns frames don't read well
# as a still. This renders its own bigger, higher-contrast text over the same
# hook background image the video uses, sized for a small feed thumbnail.

def _wrap_full(text: str, max_chars: int) -> list[str]:
    """Like the shared _wrap(), but never drops words — a thumbnail must show
    the complete hook, not a silently truncated prefix of it."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 <= max_chars:
            current = f"{current} {word}".strip()
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _thumbnail_overlay(hook_text: str) -> str:
    filters = [f"scale={_W}:{_H}:force_original_aspect_ratio=increase,crop={_W}:{_H}"]

    lines = _wrap_full(hook_text, max_chars=18)
    # Shrink font as the hook gets longer instead of truncating it —
    # thumbnails need to show the whole hook, not a cut-off fragment.
    if len(lines) <= 3:
        fontsize, line_spacing = 68, 84
    elif len(lines) == 4:
        fontsize, line_spacing = 56, 70
    else:
        fontsize, line_spacing = 46, 58

    block_height = len(lines) * line_spacing
    start_y = int(_H * 0.60) - block_height // 2
    for idx, line in enumerate(lines):
        y = start_y + idx * line_spacing
        filters.append(
            f"drawtext=text='{_esc(line)}':fontfile='{_FONT_PATH}':fontsize={fontsize}"
            f":fontcolor=white:x=(w-text_w)/2:y={y}"
            f":shadowcolor=black:shadowx=4:shadowy=4"
            f":box=1:boxcolor=black@0.5:boxborderw=20"
        )

    return ",".join(filters)


def build_thumbnail(script: RashifalScript, paths: RashifalPaths, force: bool = False) -> Path:
    out = paths.thumbnail
    if not force and out.exists():
        log.info("Cache hit — thumbnail exists for %s", script.date)
        return out

    # Same seeded pick as the video's hook segment, so the thumbnail matches
    # what viewers see in the first few seconds of the Short.
    hook_img = _pick_background(paths, script.date, "hook")
    vf = _thumbnail_overlay(script.hook)

    ok = _run([
        _ffmpeg(), "-y",
        "-loop", "1", "-i", _win(hook_img.resolve()),
        "-frames:v", "1",
        "-vf", vf,
        "-q:v", "2",
        _win(out.resolve()),
    ], "Build thumbnail from hook image")
    if not ok:
        raise RuntimeError(f"Thumbnail build failed for {script.date}")

    log.info("Thumbnail ready: %s", out.name)
    return out


# ── One segment: image + Ken Burns + text + its own audio ───────────────────

def _build_segment(
    img: Path,
    audio_wav: Path,
    top_label: str | None,
    body_text: str,
    tmp_dir: Path,
    tag: str,
    mode_index: int,
) -> Path:
    duration = _probe_duration(audio_wav) + 0.3
    if duration <= 0.3:
        raise RuntimeError(f"Could not probe narration duration for segment '{tag}': {audio_wav}")

    kb_clip = tmp_dir / f"kb_{tag}.mp4"
    mode = _KB_MODES[mode_index % len(_KB_MODES)]
    if not _make_kb_clip(img, kb_clip, duration, mode):
        raise RuntimeError(f"Ken Burns clip failed for segment '{tag}'")

    vf = _segment_overlay(top_label, body_text)
    out = tmp_dir / f"segment_{tag}.mp4"
    ok = _run([
        _ffmpeg(), "-y",
        "-i", _win(kb_clip.resolve()),
        "-i", _win(audio_wav.resolve()),
        "-vf", vf,
        "-c:v", "libx264", "-preset", _PRESET, "-crf", str(_CRF),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", _ABITRATE, "-ar", str(_AR), "-ac", "2",
        "-t", str(duration),
        _win(out.resolve()),
    ], f"Segment: {tag}")
    if not ok:
        raise RuntimeError(f"Segment mux failed for '{tag}'")
    return out


# ── Main composer ─────────────────────────────────────────────────────────────

def compose_short(script: RashifalScript, paths: RashifalPaths, force: bool = False) -> Path:
    out = paths.short_video
    if not force and out.exists():
        log.info("Cache hit — short.mp4 exists for %s", script.date)
        return out

    tmp_dir = paths.generated_dir / "_tmp_compose"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    segments: list[Path] = []
    idx = 0

    # Hook
    hook_img = _pick_background(paths, script.date, "hook")
    hook_wav = paths.narration_wav("hook")
    segments.append(_build_segment(hook_img, hook_wav, None, script.hook, tmp_dir, "hook", idx))
    idx += 1

    # 12 rashi segments, in the same order Gemini returned them (validated == data/rashis.json order)
    for line in script.rashis:
        rashi = rashi_by_name(line.rashi)
        img = _pick_image(paths, rashi.key, script.date)
        wav = paths.narration_wav(rashi.key)
        # Nirmala.ttc (the Devanagari font) has no glyphs for the ♈-♓ Unicode
        # symbols — drawtext renders them as broken boxes, so name_hindi only.
        segments.append(_build_segment(img, wav, rashi.name_hindi, line.text, tmp_dir, rashi.key, idx))
        idx += 1

    # CTA
    cta_img = _pick_background(paths, script.date, "cta")
    cta_wav = paths.narration_wav("cta")
    segments.append(_build_segment(cta_img, cta_wav, None, script.cta, tmp_dir, "cta", idx))

    # Concat all segments (-c copy — safe since every segment shares the same codec/params)
    concat_list = tmp_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{_win(s.resolve())}'" for s in segments), encoding="utf-8"
    )
    ok = _run([
        _ffmpeg(), "-y",
        "-f", "concat", "-safe", "0",
        "-i", _win(concat_list.resolve()),
        "-c", "copy",
        "-movflags", "+faststart",
        _win(out.resolve()),
    ], "Concat segments -> short.mp4")
    if not ok:
        raise RuntimeError(f"Final concat failed for {script.date}")

    total = _probe_duration(out)
    log.info("short.mp4 ready for %s (%.1fs)", script.date, total)
    if total > _MAX_DURATION:
        log.warning(
            "Total duration %.1fs exceeds configured max %.1fs — consider tightening the script prompt",
            total, _MAX_DURATION,
        )

    shutil.rmtree(tmp_dir, ignore_errors=True)

    build_thumbnail(script, paths, force=force)

    return out
