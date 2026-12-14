"""
pipeline/composer/ffmpeg.py

Assembles the final YouTube Short (25-35s) per verse:

  Segment 1 — Sanskrit Chant  (5-8s)   chant.mp3   + Sanskrit text overlay
  Segment 2 — Hindi Narration (15-20s)  narration.wav + Hindi meaning overlay
  Segment 3 — Life Lesson     (pad)     background ambience + lesson text

Video track: 5 images with Ken Burns, crossfade between scenes.
Audio track: chant → narration → optional ambience, normalised to -14 LUFS.
Output:      outputs/shorts/short_chNN_vNN.mp4  (1080×1920, 30fps, H264)

Running environment: WSL Python → Windows FFmpeg via WSL interop.
  • FFmpeg binary : /mnt/c/...ffmpeg.exe  (WSL interop path)
  • File arguments: C:/...               (Windows paths FFmpeg.exe understands)
"""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from config.loader import get
from pipeline.models import GeneratedContent, Verse, VersePaths

log = logging.getLogger(__name__)


# ── Path utilities (WSL ↔ Windows) ───────────────────────────────────────────

def _wsl_to_win(path: Path | str) -> str:
    """Convert /mnt/c/foo/bar  →  C:/foo/bar  for Windows FFmpeg arguments."""
    s = str(path).replace("\\", "/")
    m = re.match(r"^/mnt/([a-zA-Z])/(.*)", s)
    if m:
        return f"{m.group(1).upper()}:/{m.group(2)}"
    return s  # already a Windows path or relative


def _win_to_wsl(path: str) -> str:
    """Convert C:/foo/bar  →  /mnt/c/foo/bar  for the FFmpeg binary call from WSL."""
    s = path.replace("\\", "/")
    m = re.match(r"^([a-zA-Z]):/?(.*)", s)
    if m:
        return f"/mnt/{m.group(1).lower()}/{m.group(2)}"
    return s


def _ffmpeg() -> str:
    import sys
    configured = get("paths.ffmpeg", "ffmpeg")
    return configured if sys.platform == "win32" else _win_to_wsl(configured)


def _ffprobe() -> str:
    import sys
    configured = get("paths.ffprobe", "ffprobe")
    return configured if sys.platform == "win32" else _win_to_wsl(configured)


def _win(path: Path) -> str:
    """Return path as a string suitable for FFmpeg file arguments.
    On Windows: plain Windows path. On WSL: convert /mnt/c/... → C:/...
    """
    import sys
    if sys.platform == "win32":
        return str(path)
    return _wsl_to_win(path)


def _font_path(win_path: str) -> str:
    """Escape a Windows font path for FFmpeg drawtext (colon must be \\:)."""
    return win_path.replace(":", "\\:")


# ── Config shortcuts ──────────────────────────────────────────────────────────

_W = get("composer.width", 1080)
_H = get("composer.height", 1920)
_FPS = get("composer.fps", 30)
_CRF = get("composer.crf", 20)
_PRESET = get("composer.preset", "fast")
_ABITRATE = get("composer.audio_bitrate", "192k")
_AR = get("composer.audio_sample_rate", 48000)
_FONT_DEV = get("paths.fonts.devanagari", "C:/Windows/Fonts/Nirmala.ttc")
_FADE = get("composer.short.fade_duration", 1.0)
_IMG_SEC = get("composer.short.image_display_seconds", 4)
_MIN_DUR = get("composer.short.min_duration", 25)
_MAX_DUR = get("composer.short.max_duration", 35)


# ── Timing dataclass ──────────────────────────────────────────────────────────

@dataclass
class Timings:
    hook: float        # duration of hook segment (1-3s)
    chant: float       # duration of chant segment
    narration: float   # duration of narration segment
    lesson: float      # duration of lesson pad segment
    total: float       # total video duration (clamped 25-60s)


# ── Text helpers ──────────────────────────────────────────────────────────────

def _esc(text: str) -> str:
    """Escape special chars for FFmpeg drawtext filter."""
    return (
        text
        .replace("\\", "\\\\")
        .replace("'",  "’")   # replace apostrophe → right single quote
        .replace(":",  "\\:")
        .replace("[",  "\\[")
        .replace("]",  "\\]")
        .replace(",",  "\\,")
    )


def _wrap(text: str, max_chars: int = 30) -> list[str]:
    """Word-wrap text into lines of at most max_chars."""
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
    return lines[:3]


def _hindi_numerals(n: int) -> str:
    d = {"0":"०","1":"१","2":"२","3":"३","4":"४",
         "5":"५","6":"६","7":"७","8":"८","9":"९"}
    return "".join(d[c] for c in str(n))


# ── FFmpeg helpers ────────────────────────────────────────────────────────────

def _probe_duration(path: Path) -> float:
    result = subprocess.run(
        [_ffprobe(), "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", _win(path)],
        capture_output=True, text=True,
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def _run(cmd: list[str], label: str = "") -> bool:
    if label:
        log.info("FFmpeg: %s", label)
    log.debug("CMD: %s", " ".join(cmd[:6]) + " …")
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        log.error("FFmpeg failed (rc=%d): %s", r.returncode, r.stderr[-600:])
        return False
    return True


# ── Ken Burns clip generator ──────────────────────────────────────────────────

_KB_MODES = ["zoom_in", "zoom_out", "zoom_in_left", "zoom_out_right"]

def _kb_filter(duration: float, mode: str) -> str:
    fps = _FPS
    d = int(duration * fps)
    z_step = get("composer.ken_burns.zoom_step", 0.0003)
    z_end  = get("composer.ken_burns.zoom_end",  1.3)

    if mode == "zoom_in":
        zf = f"zoompan=z='min(zoom+{z_step},{z_end})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif mode == "zoom_out":
        zf = f"zoompan=z='if(lte(zoom,1.001),{z_end},max(1.001,zoom-{z_step}))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif mode == "zoom_in_left":
        zf = f"zoompan=z='min(zoom+{z_step},1.25)':x='if(lte(zoom,1),0,iw/2-(iw/zoom/2))':y='ih/2-(ih/zoom/2)'"
    else:  # zoom_out_right
        zf = f"zoompan=z='if(lte(zoom,1.001),1.25,max(1.001,zoom-{z_step}))':x='if(gte(zoom,1.2),iw-(iw/zoom),iw/2-(iw/zoom/2))':y='ih/2-(ih/zoom/2)'"

    return (
        f"scale={_W*2}:{_H*2}:force_original_aspect_ratio=increase,"
        f"crop={_W*2}:{_H*2},"
        f"{zf}:d={d}:s={_W}x{_H}:fps={fps}"
    )


def _make_kb_clip(img: Path, out: Path, duration: float, mode: str) -> bool:
    if out.exists():
        return True
    return _run([
        _ffmpeg(), "-y",
        "-loop", "1", "-i", _win(img.resolve()),
        "-vf", _kb_filter(duration, mode),
        "-t", str(duration),
        "-c:v", "libx264", "-preset", _PRESET, "-crf", str(_CRF),
        "-pix_fmt", "yuv420p", "-an",
        _win(out.resolve()),
    ], f"Ken Burns clip: {img.name}")


# ── Visual track (concat Ken Burns clips) ────────────────────────────────────

def _build_visual_track(
    images: list[Path], tmp_dir: Path, clip_duration: float
) -> Path | None:
    clips: list[Path] = []
    for i, img in enumerate(images):
        clip = tmp_dir / f"kb_{i+1}.mp4"
        mode = _KB_MODES[i % len(_KB_MODES)]
        if not _make_kb_clip(img, clip, clip_duration, mode):
            return None
        clips.append(clip)

    concat_list = tmp_dir / "concat.txt"
    # Use absolute paths — FFmpeg resolves relative paths in concat files
    # relative to the concat file's own directory, causing doubled paths.
    concat_list.write_text(
        "\n".join(f"file '{_win(c.resolve())}'" for c in clips), encoding="utf-8"
    )
    visual = tmp_dir / "visual.mp4"
    if visual.exists():
        visual.unlink()

    ok = _run([
        _ffmpeg(), "-y",
        "-f", "concat", "-safe", "0",
        "-i", _win(concat_list.resolve()),
        "-c", "copy",
        _win(visual),
    ], "Concat Ken Burns clips → visual track")
    return visual if ok else None


# ── Audio mix ─────────────────────────────────────────────────────────────────

def _build_audio_mix(paths: VersePaths, timings: Timings, tmp_dir: Path) -> Path | None:
    """
    Mix:  hook (0s) + chant (after hook) + narration (after hook+chant)
    Normalize to -14 LUFS.
    """
    mixed = tmp_dir / "audio_mix.wav"
    if mixed.exists():
        mixed.unlink()

    hook_delay_ms  = 0
    chant_delay_ms = int(timings.hook * 1000)
    narr_delay_ms  = int((timings.hook + timings.chant) * 1000)

    has_hook = paths.hook_audio.exists()

    if has_hook:
        filter_complex = (
            f"[0:a]adelay={hook_delay_ms}|{hook_delay_ms}[hook];"
            f"[1:a]adelay={chant_delay_ms}|{chant_delay_ms}[chant];"
            f"[2:a]adelay={narr_delay_ms}|{narr_delay_ms}[narr];"
            f"[hook][chant][narr]amix=inputs=3:duration=longest:normalize=0[mix];"
            f"[mix]loudnorm=I=-14:LRA=11:TP=-1.5[out]"
        )
        inputs = [
            "-i", _win(paths.hook_audio.resolve()),
            "-i", _win(paths.chant_audio.resolve()),
            "-i", _win(paths.narration_audio.resolve()),
        ]
    else:
        filter_complex = (
            f"[0:a]adelay={chant_delay_ms}|{chant_delay_ms}[chant];"
            f"[1:a]adelay={narr_delay_ms}|{narr_delay_ms}[narr];"
            f"[chant][narr]amix=inputs=2:duration=longest:normalize=0[mix];"
            f"[mix]loudnorm=I=-14:LRA=11:TP=-1.5[out]"
        )
        inputs = [
            "-i", _win(paths.chant_audio.resolve()),
            "-i", _win(paths.narration_audio.resolve()),
        ]

    ok = _run([
        _ffmpeg(), "-y",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-t", str(timings.total),
        "-ar", str(_AR), "-ac", "2",
        _win(mixed.resolve()),
    ], "Mix audio tracks → audio_mix.wav")
    return mixed if ok else None


# ── Text overlay filter string ────────────────────────────────────────────────

def _text_overlays(verse: Verse, content: GeneratedContent, timings: Timings) -> str:
    font    = _font_path(_FONT_DEV)
    t_hook  = timings.hook
    t_chant_end = t_hook + timings.chant
    t_total = timings.total

    filters: list[str] = []

    # ── Hook line — centered, large, shown during hook segment only ───────────
    if content.hook_line:
        hook_lines = _wrap(content.hook_line, max_chars=22)
        hook_spacing = 64
        hook_block = len(hook_lines) * hook_spacing
        hook_start_y = (_H - hook_block) // 2  # vertically centered
        for idx, line in enumerate(hook_lines):
            y = hook_start_y + idx * hook_spacing
            filters.append(
                f"drawtext=text='{_esc(line)}':fontfile='{font}':fontsize=52"
                f":fontcolor=white:x=(w-text_w)/2:y={y}"
                f":shadowcolor=black:shadowx=3:shadowy=3"
                f":enable='between(t,0,{t_hook:.2f})'"
            )

    # ── Top label — visible after hook ends ───────────────────────────────────
    ch = _hindi_numerals(verse.chapter)
    vs = _hindi_numerals(verse.verse)
    label = _esc(f"भगवद्गीता  |  अध्याय {ch}  ·  श्लोक {vs}")
    filters.append(
        f"drawtext=text='{label}':fontfile='{font}':fontsize=42:fontcolor=white"
        f":x=(w-text_w)/2:y=55:shadowcolor=black:shadowx=2:shadowy=2"
        f":enable='gte(t,{t_hook:.2f})'"
    )

    # ── Sanskrit text — shown during chant segment (after hook) ──────────────
    skt_lines = []
    for l in verse.sanskrit.split("\n"):
        l = re.sub(r"\|\|\d+-\d+\|\|", "", l)
        l = re.sub(r"\|", "", l).strip()
        if l:
            skt_lines.append(l)

    line_spacing = 58
    block_height = len(skt_lines) * line_spacing
    skt_start_y  = _H - 90 - block_height
    for idx, line in enumerate(skt_lines):
        y = skt_start_y + idx * line_spacing
        filters.append(
            f"drawtext=text='{_esc(line)}':fontfile='{font}':fontsize=40"
            f":fontcolor=gold:x=(w-text_w)/2:y={y}"
            f":shadowcolor=black:shadowx=2:shadowy=2"
            f":enable='between(t,{t_hook:.2f},{t_chant_end:.2f})'"
        )

    # ── Fade in / fade out ────────────────────────────────────────────────────
    filters.append(f"fade=out:st={t_total - _FADE:.2f}:d={_FADE}")

    return ",".join(filters)


# ── Final mux ─────────────────────────────────────────────────────────────────

def _final_mux(
    verse: Verse,
    content: GeneratedContent,
    visual: Path,
    audio: Path,
    timings: Timings,
    out: Path,
) -> bool:
    vf = _text_overlays(verse, content, timings)
    return _run([
        _ffmpeg(), "-y",
        "-i", _win(visual.resolve()),
        "-i", _win(audio.resolve()),
        "-vf", vf,
        "-c:v", "libx264", "-preset", _PRESET, "-crf", str(_CRF),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", _ABITRATE, "-ar", str(_AR), "-ac", "2",
        "-t", str(timings.total),
        "-movflags", "+faststart",
        _win(out.resolve()),
    ], f"Final mux → {out.name}")


# ── Main composer ─────────────────────────────────────────────────────────────

class ShortComposer:
    def compose(
        self,
        verse: Verse,
        content: GeneratedContent,
        paths: VersePaths,
        force: bool = False,
    ) -> Path:
        out_dir = Path(get("paths.outputs_dir", "outputs")) / "shorts"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"short_{verse.id}.mp4"

        if not force and out.exists():
            log.info("Cache hit — short exists for %s", verse.id)
            return out

        tmp_dir = paths.base_dir / "_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        # ── Timing ────────────────────────────────────────────────────────────
        t_hook  = _probe_duration(paths.hook_audio) if paths.hook_audio.exists() else 0.0
        t_chant = _probe_duration(paths.chant_audio)
        t_narr  = _probe_duration(paths.narration_audio)
        raw_total = t_hook + t_chant + t_narr
        t_lesson = max(0.0, _MIN_DUR - raw_total)
        t_total  = min(raw_total + t_lesson, float(_MAX_DUR))
        timings = Timings(hook=t_hook, chant=t_chant, narration=t_narr, lesson=t_lesson, total=t_total)

        log.info(
            "%s timings — hook:%.1fs chant:%.1fs narr:%.1fs total:%.1fs",
            verse.id, t_hook, t_chant, t_narr, t_total,
        )

        # ── Visual track ──────────────────────────────────────────────────────
        images = [p for p in paths.scene_images if p.exists()]
        if not images:
            log.error("No scene images found for %s — run image step first", verse.id)
            raise FileNotFoundError(f"No scene images for {verse.id}")

        clip_dur = t_total / len(images)
        visual = _build_visual_track(images, tmp_dir, clip_dur)
        if visual is None:
            raise RuntimeError(f"Visual track failed for {verse.id}")

        # ── Audio mix ─────────────────────────────────────────────────────────
        audio = _build_audio_mix(paths, timings, tmp_dir)
        if audio is None:
            raise RuntimeError(f"Audio mix failed for {verse.id}")

        # ── Final mux with text overlays ──────────────────────────────────────
        if not _final_mux(verse, content, visual, audio, timings, out):
            raise RuntimeError(f"Final mux failed for {verse.id}")

        log.info("Short ready: %s (%.1fs)", out.name, t_total)

        # Clean up temp files
        for f in tmp_dir.iterdir():
            f.unlink(missing_ok=True)
        tmp_dir.rmdir()

        return out


# ── Convenience function ──────────────────────────────────────────────────────

def compose_short(
    verse: Verse,
    content: GeneratedContent,
    paths: VersePaths,
    force: bool = False,
) -> Path:
    """Top-level helper used by main.py."""
    return ShortComposer().compose(verse, content, paths, force=force)
