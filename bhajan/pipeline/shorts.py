"""
bhajan/pipeline/shorts.py

Creates 3 YouTube Shorts (portrait 1080×1920) from a bhajan audio file.

Each Short:
  - Audio: clip extracted from bhajan at detected timestamp (intro / chorus / outro)
  - Video: scene images cropped to portrait via center-fill + Ken Burns zoom
  - Overlay:
      top area  — hook line (large, centered, punchy Hindi text)
      bottom    — "पूरा भजन सुनें ↓" CTA  +  video URL  +  bhajan title
  - Fade in / fade out

Output: bhajan/generated/{name}/short_01.mp4, short_02.mp4, short_03.mp4
"""

from __future__ import annotations

import logging
from pathlib import Path

from config.loader import get
from bhajan.pipeline.models import (
    BhajanGeneratedContent,
    BhajanMeta,
    BhajanPaths,
    ClipSpec,
)
from pipeline.composer.ffmpeg import _ffmpeg, _win, _run

log = logging.getLogger(__name__)

_W      = 1080
_H      = 1920
_FPS    = get("composer.fps", 30)
_CRF    = get("composer.crf", 20)
_PRESET = get("composer.preset", "fast")
_AB     = get("composer.audio_bitrate", "192k")
_AR     = get("composer.audio_sample_rate", 48000)
_FONT   = get("paths.fonts.devanagari", "C:/Windows/Fonts/Nirmala.ttc")
_FADE   = 0.5

_KB_MODES = ["zoom_in", "zoom_out", "zoom_in_left", "zoom_out_right"]


def _font_path(p: str) -> str:
    return p.replace(":", "\\:")


def _esc(text: str) -> str:
    return (
        text
        .replace("\\", "\\\\")
        .replace("'",  "'")
        .replace(":",  "\\:")
        .replace("[",  "\\[")
        .replace("]",  "\\]")
        .replace(",",  "\\,")
    )


def _wrap(text: str, max_chars: int = 20) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for word in words:
        if len(cur) + len(word) + 1 <= max_chars:
            cur = f"{cur} {word}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines[:3]


def _portrait_kb_filter(duration: float, mode: str) -> str:
    """
    Scale a landscape image to fill the portrait 1080×1920 frame (center-fill crop)
    then apply Ken Burns zoom. Landscape images are zoomed in and center-cropped —
    works well for Indian devotional art where subjects are centered.
    """
    total_d  = int(duration * _FPS)
    zoom_dur = get("bhajan.ken_burns.zoom_duration_seconds", 4)  # seconds of zoom motion
    zf       = int(zoom_dur * _FPS)                               # frames to animate zoom
    z_step   = get("composer.ken_burns.zoom_step", 0.0003)
    z_end    = get("composer.ken_burns.zoom_end",  1.3)

    # Scale to fill portrait, then crop to exact portrait size
    fill = (
        f"scale={_W*2}:{_H*2}:force_original_aspect_ratio=increase,"
        f"crop={_W*2}:{_H*2}"
    )

    # Ease-out: step tapers linearly to 0 at frame `zf` — zoom glides to a natural stop, no snap.
    # After frame `zf`, max(0,...) returns 0 so step=0 and zoom freezes at whatever it reached.
    taper = f"max(0,({zf}-on)/{zf})"

    if mode == "zoom_in":
        zexpr = f"min(zoom+{z_step}*{taper},{z_end})"
        zpan  = f"zoompan=z='{zexpr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif mode == "zoom_out":
        zexpr = f"if(lte(zoom,1.001),{z_end},max(1.001,zoom-{z_step}*{taper}))"
        zpan  = f"zoompan=z='{zexpr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif mode == "zoom_in_left":
        zexpr = f"min(zoom+{z_step}*{taper},1.25)"
        zpan  = f"zoompan=z='{zexpr}':x='0':y='ih/2-(ih/zoom/2)'"
    else:  # zoom_out_right
        zexpr = f"if(lte(zoom,1.001),1.25,max(1.001,zoom-{z_step}*{taper}))"
        zpan  = f"zoompan=z='{zexpr}':x='iw-(iw/zoom)':y='ih/2-(ih/zoom/2)'"

    return f"{fill},{zpan}:d={total_d}:s={_W}x{_H}:fps={_FPS}"


def _build_portrait_visual(
    images: list[Path], clip_dur: float, tmp_dir: Path, clip_index: int
) -> Path | None:
    n_img    = max(1, min(len(images), int(clip_dur / 4) + 1))
    selected = images[:n_img]
    img_dur  = clip_dur / len(selected)
    clips: list[Path] = []

    for i, img in enumerate(selected):
        out  = tmp_dir / f"kb_{i+1}.mp4"
        mode = _KB_MODES[i % len(_KB_MODES)]
        ok = _run([
            _ffmpeg(), "-y",
            "-loop", "1", "-i", _win(img.resolve()),
            "-vf", _portrait_kb_filter(img_dur, mode),
            "-t", str(img_dur),
            "-c:v", "libx264", "-preset", _PRESET, "-crf", str(_CRF),
            "-pix_fmt", "yuv420p", "-an",
            _win(out.resolve()),
        ], f"Short {clip_index} KB clip {i+1}")
        if not ok:
            return None
        clips.append(out)

    concat = tmp_dir / "concat.txt"
    concat.write_text(
        "\n".join(f"file '{_win(c.resolve())}'" for c in clips),
        encoding="utf-8",
    )
    visual = tmp_dir / "visual.mp4"
    if visual.exists():
        visual.unlink()
    ok = _run([
        _ffmpeg(), "-y",
        "-f", "concat", "-safe", "0",
        "-i", _win(concat.resolve()),
        "-c", "copy",
        _win(visual),
    ], f"Short {clip_index}: concat portrait clips")
    return visual if ok else None


def _extract_audio_clip(
    paths: BhajanPaths, clip: ClipSpec, tmp_dir: Path
) -> Path | None:
    out = tmp_dir / "audio_clip.aac"
    ok = _run([
        _ffmpeg(), "-y",
        "-i", _win(paths.audio.resolve()),
        "-ss", str(clip.start_seconds),
        "-t",  str(clip.duration_seconds),
        "-c:a", "aac", "-b:a", _AB, "-ar", str(_AR), "-ac", "2",
        _win(out.resolve()),
    ], f"Extract audio clip {clip.index} ({clip.label})")
    return out if ok else None


def _text_overlays(
    meta: BhajanMeta,
    content: BhajanGeneratedContent,
    clip: ClipSpec,
    video_url: str,
    duration: float,
) -> str:
    font     = _font_path(_FONT)
    filters: list[str] = []

    # ── Hook line — upper center, large ───────────────────────────────────────
    hook = clip.hook_text or (
        content.short_hooks[clip.index - 1]
        if clip.index <= len(content.short_hooks) else ""
    )
    if hook:
        hook_lines = _wrap(hook, max_chars=18)
        line_h     = 76
        block_h    = len(hook_lines) * line_h
        start_y    = (_H // 4) - (block_h // 2)
        for idx, line in enumerate(hook_lines):
            y = start_y + idx * line_h
            filters.append(
                f"drawtext=text='{_esc(line)}'"
                f":fontfile='{font}':fontsize=60:fontcolor=white"
                f":x=(w-text_w)/2:y={y}"
                f":shadowcolor=black:shadowx=3:shadowy=3"
                f":box=1:boxcolor=black@0.4:boxborderw=14"
            )

    # ── CTA — bottom area ─────────────────────────────────────────────────────
    cta = _esc("पूरा भजन सुनें ↓")
    filters.append(
        f"drawtext=text='{cta}'"
        f":fontfile='{font}':fontsize=44:fontcolor=yellow"
        f":x=(w-text_w)/2:y=h-260"
        f":shadowcolor=black:shadowx=2:shadowy=2"
    )

    # Tell viewer the link is in description (URL text in video is not clickable)
    if video_url:
        filters.append(
            f"drawtext=text='Link in Description ↓'"
            f":fontfile='{font}':fontsize=32:fontcolor=yellow"
            f":x=(w-text_w)/2:y=h-200"
            f":shadowcolor=black:shadowx=2:shadowy=2"
        )

    # Bhajan title — very bottom
    title = _esc(meta.title or meta.name.replace("_", " ").title())
    filters.append(
        f"drawtext=text='{title}'"
        f":fontfile='{font}':fontsize=34:fontcolor=gold"
        f":x=(w-text_w)/2:y=h-140"
        f":shadowcolor=black:shadowx=2:shadowy=2"
    )

    # Fade in / out
    filters.append(
        f"fade=in:0:{int(_FPS * _FADE)},"
        f"fade=out:st={duration - _FADE:.2f}:d={_FADE}"
    )

    return ",".join(filters)


def _make_short(
    meta: BhajanMeta,
    content: BhajanGeneratedContent,
    clip: ClipSpec,
    paths: BhajanPaths,
    images: list[Path],
    video_url: str,
    force: bool,
) -> Path:
    out = paths.short_video(clip.index)
    if not force and out.exists():
        log.info("Cache hit — short %d for %s", clip.index, meta.name)
        return out

    tmp_dir = paths.generated_dir / f"_tmp_short_{clip.index}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    duration = clip.duration_seconds

    visual = _build_portrait_visual(images, duration, tmp_dir, clip.index)
    if visual is None:
        raise RuntimeError(f"Portrait visual track failed for short {clip.index}")

    audio = _extract_audio_clip(paths, clip, tmp_dir)
    if audio is None:
        raise RuntimeError(f"Audio clip extraction failed for short {clip.index}")

    vf = _text_overlays(meta, content, clip, video_url, duration)

    ok = _run([
        _ffmpeg(), "-y",
        "-i", _win(visual.resolve()),
        "-i", _win(audio.resolve()),
        "-vf", vf,
        "-c:v", "libx264", "-preset", _PRESET, "-crf", str(_CRF),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", _AB, "-ar", str(_AR), "-ac", "2",
        "-t", str(duration),
        "-movflags", "+faststart",
        _win(out.resolve()),
    ], f"Short {clip.index}: final mux → {out.name}")

    if not ok:
        raise RuntimeError(f"Short {clip.index} mux failed for {meta.name}")

    for f in tmp_dir.iterdir():
        f.unlink(missing_ok=True)
    tmp_dir.rmdir()

    log.info("Short %d ready: %s (%.1fs, %s)", clip.index, out.name, duration, clip.label)
    return out


def compose_shorts(
    meta: BhajanMeta,
    content: BhajanGeneratedContent,
    clips: list[ClipSpec],
    paths: BhajanPaths,
    video_url: str = "",
    force: bool = False,
) -> list[Path]:
    images = [
        paths.scene_image(i)
        for i in range(1, 16)
        if paths.scene_image(i).exists()
    ]
    if not images:
        raise FileNotFoundError(
            f"No scene images for {meta.name} — run images step first"
        )

    results: list[Path] = []
    for clip in clips:
        p = _make_short(meta, content, clip, paths, images, video_url, force)
        results.append(p)
    return results
