"""
bhajan/pipeline/video.py

Composes the full bhajan video (landscape 1920×1080).

  - Up to 10 scene images with Ken Burns, distributed across the full audio duration
  - Bhajan MP3 audio as-is (no mixing — Suno audio is already produced)
  - Text overlays: title (top center) + deity label (lower-third)
  - Fade in / fade out
  - Output: bhajan/generated/{name}/full_video.mp4  (1920×1080, 30fps, H264)

Reuses path utilities and Ken Burns helpers from pipeline/composer/ffmpeg.py.
"""

from __future__ import annotations

import logging
from pathlib import Path

from config.loader import get
from bhajan.pipeline.models import BhajanGeneratedContent, BhajanMeta, BhajanPaths
from pipeline.composer.ffmpeg import _ffmpeg, _ffprobe, _win, _run, _probe_duration

log = logging.getLogger(__name__)

_W      = 1920
_H      = 1080
_FPS    = get("composer.fps", 30)
_CRF    = get("composer.crf", 20)
_PRESET = get("composer.preset", "fast")
_AB     = get("composer.audio_bitrate", "192k")
_AR     = get("composer.audio_sample_rate", 48000)
_FONT   = get("paths.fonts.devanagari", "C:/Windows/Fonts/Nirmala.ttc")
_FADE   = get("composer.short.fade_duration", 1.0)

_KB_MODES = ["zoom_in", "zoom_out", "zoom_in_left", "zoom_out_right"]


def _font_path(p: str) -> str:
    return p.replace(":", "\\:")


def _esc(text: str) -> str:
    return (
        text
        .replace("\\", "\\\\")
        .replace("'",  "’")
        .replace(":",  "\\:")
        .replace("[",  "\\[")
        .replace("]",  "\\]")
        .replace(",",  "\\,")
    )


def _kb_filter(duration: float, mode: str) -> str:
    total_d  = int(duration * _FPS)
    zoom_dur = get("bhajan.ken_burns.zoom_duration_seconds", 4)  # seconds of zoom motion
    zf       = int(zoom_dur * _FPS)                               # frames to animate zoom
    z_step   = get("composer.ken_burns.zoom_step", 0.0003)
    z_end    = get("composer.ken_burns.zoom_end",  1.3)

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

    return (
        f"scale={_W*2}:{_H*2}:force_original_aspect_ratio=increase,"
        f"crop={_W*2}:{_H*2},"
        f"{zpan}:d={total_d}:s={_W}x{_H}:fps={_FPS}"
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
    ], f"Ken Burns (landscape): {img.name}")


def _make_stock_clip(src: Path, out: Path, duration: float) -> bool:
    """Trim/loop a stock video to the scene slot, normalized to 1920×1080@fps."""
    if out.exists():
        return True
    return _run([
        _ffmpeg(), "-y",
        "-stream_loop", "-1",       # loop if the clip is shorter than the slot
        "-i", _win(src.resolve()),
        "-t", str(duration),
        "-vf", (
            f"scale={_W}:{_H}:force_original_aspect_ratio=increase,"
            f"crop={_W}:{_H},fps={_FPS}"
        ),
        "-c:v", "libx264", "-preset", _PRESET, "-crf", str(_CRF),
        "-pix_fmt", "yuv420p", "-an",
        _win(out.resolve()),
    ], f"Stock clip: {src.name}")


def _build_visual(media: list[Path], tmp_dir: Path, clip_dur: float) -> Path | None:
    clips: list[Path] = []
    kb_i = 0
    for i, item in enumerate(media):
        out = tmp_dir / f"kb_{i+1}.mp4"
        if item.suffix.lower() == ".mp4":
            ok = _make_stock_clip(item, out, clip_dur)
        else:
            mode = _KB_MODES[kb_i % len(_KB_MODES)]
            kb_i += 1
            ok = _make_kb_clip(item, out, clip_dur, mode)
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
    ], "Concat landscape clips → visual track")
    return visual if ok else None


def _text_overlays(meta: BhajanMeta, total: float) -> str:
    font    = _font_path(_FONT)
    filters: list[str] = []

    # Subtle warm grade unifies AI art and photoreal stock into one look
    if get("bhajan.video.warm_grade", True):
        filters.append(
            "eq=saturation=1.05,colorbalance=rm=0.04:gm=0.005:bm=-0.05"
        )

    # Title — top center, throughout
    title = _esc(meta.title or meta.name.replace("_", " ").title())
    filters.append(
        f"drawtext=text='{title}':fontfile='{font}':fontsize=56:fontcolor=white"
        f":x=(w-text_w)/2:y=40"
        f":shadowcolor=black:shadowx=3:shadowy=3"
        f":box=1:boxcolor=black@0.35:boxborderw=12"
    )

    # Deity lower-third — persistent
    if meta.deity:
        deity = _esc(meta.deity)
        filters.append(
            f"drawtext=text='🙏 {deity} 🙏':fontfile='{font}':fontsize=38:fontcolor=gold"
            f":x=60:y=h-100"
            f":shadowcolor=black:shadowx=2:shadowy=2"
        )

    # Fade in / out
    filters.append(
        f"fade=in:0:{int(_FPS * _FADE)},"
        f"fade=out:st={total - _FADE:.2f}:d={_FADE}"
    )

    return ",".join(filters)


class BhajanVideoComposer:
    def compose(
        self,
        meta: BhajanMeta,
        content: BhajanGeneratedContent,
        paths: BhajanPaths,
        force: bool = False,
    ) -> Path:
        out = paths.full_video
        if not force and out.exists():
            log.info("Cache hit — full_video exists for %s", meta.name)
            return out

        if not paths.audio.exists():
            raise FileNotFoundError(f"Audio file not found: {paths.audio}")

        total = _probe_duration(paths.audio)
        if total <= 0:
            raise RuntimeError(f"Could not probe audio duration: {paths.audio}")

        log.info("Bhajan duration: %.1fs (%.1f min)", total, total / 60)

        # Ordered media per scene index: AI image, else stock video, else stock
        # photo. Missing indices (e.g. a stock query that found nothing) are
        # skipped — remaining visuals just spread wider.
        max_scan = max(get("bhajan.scenes.max_scenes", 15), 15)
        media: list[Path] = []
        for i in range(1, max_scan + 1):
            for candidate in (
                paths.scene_image(i),
                paths.scene_stock_video(i),
                paths.scene_stock_photo(i),
            ):
                if candidate.exists():
                    media.append(candidate)
                    break
        if not media:
            raise FileNotFoundError(f"No scene media found for {meta.name} — run images step first")

        clip_dur = total / len(media)
        n_stock = sum(1 for m in media if "_stock" in m.name)
        log.info(
            "Using %d visuals (%d generated, %d stock) at %.1fs each",
            len(media), len(media) - n_stock, n_stock, clip_dur,
        )

        tmp_dir = paths.generated_dir / "_tmp_video"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        visual = _build_visual(media, tmp_dir, clip_dur)
        if visual is None:
            raise RuntimeError(f"Visual track build failed for {meta.name}")

        vf = _text_overlays(meta, total)

        ok = _run([
            _ffmpeg(), "-y",
            "-i", _win(visual.resolve()),
            "-i", _win(paths.audio.resolve()),
            "-vf", vf,
            "-c:v", "libx264", "-preset", _PRESET, "-crf", str(_CRF),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", _AB, "-ar", str(_AR), "-ac", "2",
            "-t", str(total),
            "-movflags", "+faststart",
            _win(out.resolve()),
        ], f"Final mux → {out.name}")

        if not ok:
            raise RuntimeError(f"Video composition failed for {meta.name}")

        for f in tmp_dir.iterdir():
            f.unlink(missing_ok=True)
        tmp_dir.rmdir()

        log.info("Full video ready: %s (%.1fs)", out.name, total)
        return out


def compose_video(
    meta: BhajanMeta,
    content: BhajanGeneratedContent,
    paths: BhajanPaths,
    force: bool = False,
) -> Path:
    return BhajanVideoComposer().compose(meta, content, paths, force=force)
