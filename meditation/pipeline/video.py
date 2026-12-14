from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from config.loader import get
from meditation.pipeline.models import MeditationMeta, MeditationPaths

log = logging.getLogger(__name__)


def _ffmpeg(args: list[str]) -> None:
    cmd = [get("paths.ffmpeg", "ffmpeg")] + args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed:\n{result.stderr[-2000:]}")


def _compose_from_video(visual: Path, audio: Path, out: Path, duration_sec: int) -> None:
    """Loop a short stock video clip for the full duration alongside the audio."""
    _ffmpeg([
        "-y",
        "-stream_loop", "-1", "-i", str(visual),
        "-i", str(audio),
        "-map", "0:v", "-map", "1:a",
        "-t", str(duration_sec),
        "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2",
        "-c:v", "libx264", "-preset", "fast", "-crf", "28",
        "-c:a", "copy",
        "-shortest",
        str(out),
    ])


def _compose_from_photo(visual: Path, audio: Path, out: Path, duration_sec: int) -> None:
    """Ken Burns slow zoom for long-form videos (fast two-step approach).

    Step 1: render a 30-second breathing zoom clip (~750 frames, ~2 min).
    Step 2: concat that clip N times via the concat demuxer (proper timestamps,
            no re-encode, ~30 sec) then mux with audio.
    """
    import math

    fps = 25
    loop_sec = 30
    loop_frames = loop_sec * fps
    zoom_expr = f"1+0.06*sin(PI*on/{loop_frames})"

    tmp_clip   = out.parent / "_tmp_kb_loop.mp4"
    tmp_concat = out.parent / "_tmp_concat.txt"
    tmp_video  = out.parent / "_tmp_video_only.mp4"

    # Step 1 — render the short Ken Burns loop clip (no audio)
    log.info("Rendering 30-second Ken Burns clip…")
    _ffmpeg([
        "-y",
        "-loop", "1", "-i", str(visual),
        "-vf",
        f"scale=3840:-1,"
        f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":d={loop_frames}:s=1920x1080:fps={fps}",
        "-t", str(loop_sec),
        "-c:v", "libx264", "-preset", "fast", "-crf", "26",
        "-an", str(tmp_clip),
    ])

    # Step 2 — build concat list (N copies to cover full duration)
    n_copies = math.ceil(duration_sec / loop_sec) + 1
    clip_line = f"file '{tmp_clip.resolve().as_posix()}'"
    tmp_concat.write_text("\n".join([clip_line] * n_copies), encoding="utf-8")

    log.info("Concatenating %d copies → %ds video…", n_copies, duration_sec)
    _ffmpeg([
        "-y",
        "-f", "concat", "-safe", "0", "-i", str(tmp_concat),
        "-t", str(duration_sec),
        "-c:v", "copy",
        str(tmp_video),
    ])

    # Step 3 — mux audio into the video-only file
    _ffmpeg([
        "-y",
        "-i", str(tmp_video),
        "-i", str(audio),
        "-map", "0:v", "-map", "1:a",
        "-t", str(duration_sec),
        "-c:v", "copy", "-c:a", "copy",
        "-shortest",
        str(out),
    ])

    for f in (tmp_clip, tmp_concat, tmp_video):
        try:
            f.unlink()
        except Exception:
            pass


def compose_video(
    meta: MeditationMeta, paths: MeditationPaths, force: bool = False
) -> Path:
    if not force and paths.final_video.exists():
        log.info("Cache hit — final video for %s", meta.name)
        return paths.final_video

    if not paths.loop_audio.exists():
        raise FileNotFoundError(f"Loop audio not found: {paths.loop_audio} — run generate step first")

    visual = paths.visual()
    if visual is None:
        raise FileNotFoundError(
            f"No visual found in {paths.generated_dir} — "
            "run generate step first or place visual.mp4 / visual.jpg manually"
        )

    paths.ensure()
    duration_sec = int(meta.duration_hours * 3600)

    log.info(
        "Composing %.1f-hour video from %s + %s…",
        meta.duration_hours, visual.name, paths.loop_audio.name,
    )

    if visual.suffix == ".mp4":
        _compose_from_video(visual, paths.loop_audio, paths.final_video, duration_sec)
    else:
        _compose_from_photo(visual, paths.loop_audio, paths.final_video, duration_sec)

    size_gb = paths.final_video.stat().st_size / 1e9
    log.info("Final video: %s (%.2f GB)", paths.final_video.name, size_gb)
    return paths.final_video
